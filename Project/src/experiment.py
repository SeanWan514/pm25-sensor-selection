"""Shared forecast design and scoring. The index always denotes the forecast origin."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from milestone1 import STATIONS, make_features, origin_mask

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/processed/pm25_hourly_panel.csv.gz"
ALL = "all_12"
CLIMATE = "climatology"
METRICS = ["mean_mae", "min_recall", "max_fpr"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def protocol():
    return {**read_json(ROOT / "config.json"), **read_json(ROOT / "design.json")}


def networks():
    manifest = read_json(ROOT / "outputs/artifacts/candidate_networks.json")
    triples = list(itertools.combinations(STATIONS, 3))
    if manifest["station_order"] != STATIONS or list(map(tuple, manifest["triples"])) != triples:
        raise ValueError("The Milestone 1 candidate list or station order changed.")
    picked = [tuple(x) for x in manifest["random_baseline_triples"]]
    expected = [triples[i] for i in manifest["random_baseline_indices"]]
    if picked != expected or len(set(picked)) != 20:
        raise ValueError("The 20 prespecified random networks are inconsistent.")
    groups = {"+".join(stations): stations for stations in triples}
    return groups, ["+".join(stations) for stations in picked]


def load_panel(path, cfg, *, include_test=False):
    """The development reader requests only rows through the end of selection."""
    end = cfg["test" if include_test else "selection"][1]
    index = pd.date_range(cfg["fitting"][0], end, inclusive="left", freq="h")
    pm = pd.read_csv(path, nrows=len(index), index_col="timestamp", parse_dates=["timestamp"])
    if list(pm.columns) != STATIONS or not pm.index.equals(index):
        raise ValueError("Expected the complete, ordered hourly panel from Milestone 1.")
    values = pm.to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Invalid PM2.5 value in the hourly panel.")
    return pm


def design(pm, cfg, groups):
    frame, values, flags, calendar = make_features(pm, STATIONS, cfg)
    locations = {name: i for i, name in enumerate(frame.columns)}
    network_columns = {}
    for key, stations in groups.items():
        lags = [f"{station}_lag{lag:02d}" for station in stations for lag in cfg["lags_hours"]]
        names = lags + [name + "_missing" for name in lags] + calendar
        network_columns[key] = np.array([locations[name] for name in names])
    y = pm.shift(-cfg["horizon_hours"]).to_numpy(dtype=float)
    return frame.to_numpy(dtype=float), y, len(values), network_columns


def fit_preprocessing(raw_train, n_values):
    """Only the rows with an observed label for this target enter this function."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(raw_train[:, :n_values])
    return imputer, StandardScaler().fit(imputed)


def transform(raw, n_values, preprocess):
    imputer, scaler = preprocess
    z = raw.copy()
    z[:, :n_values] = scaler.transform(imputer.transform(raw[:, :n_values]))
    return z


def target_clock(origins, cfg):
    return origins + pd.Timedelta(hours=cfg["horizon_hours"])


def fit_climatology(pm, cfg):
    start, stop = map(pd.Timestamp, cfg["fitting"])
    fitting = pm.loc[(pm.index >= start) & (pm.index < stop)]
    by_clock = fitting.groupby([fitting.index.month, fitting.index.hour]).median()
    cells = pd.MultiIndex.from_product([range(1, 13), range(24)])
    return by_clock.reindex(cells).fillna(fitting.median()).to_numpy().reshape(12, 24, len(STATIONS))


def predict_climatology(cells, times):
    return cells[times.month.to_numpy() - 1, times.hour.to_numpy()]


def warning_threshold(y, predicted, event_level, cap):
    non_event = np.isfinite(y) & (y <= event_level)
    if not non_event.any():
        raise ValueError("No observed calibration non-events for this station.")
    return float(np.quantile(predicted[non_event], 1 - cap, method="linear"))


def tally(y, pred, event_level, warning_level):
    """Six additive statistics, one row per forecast origin, any number of targets."""
    if not np.isfinite(pred).all():
        raise ValueError("Forecast missing on a common scoring timestamp.")
    observed = np.isfinite(y)
    event = observed & (y > event_level)
    negative = observed & ~event
    warned = pred > warning_level
    errors = np.where(observed, np.abs(pred - y), 0)
    return np.stack([errors, observed, event, negative, event & warned, negative & warned], axis=-1)


def safe_ratio(numerator, denominator):
    a, b = np.broadcast_arrays(numerator, denominator)
    return np.divide(a, b, out=np.full(a.shape, np.nan, dtype=float), where=b > 0)


def station_scores(total):
    error, observed, event, negative, tp, fp = total
    return dict(n_observed=int(observed), events=int(event), non_events=int(negative),
                tp=int(tp), fp=int(fp), fn=int(event - tp), tn=int(negative - fp),
                mae=float(safe_ratio(error, observed)), recall=float(safe_ratio(tp, event)),
                fpr=float(safe_ratio(fp, negative)))


def summarize(rows):
    """Equal station weights. An undefined rate at one station propagates."""
    records = []
    for key, group in rows.groupby("network", sort=False):
        if sorted(group.station) != STATIONS:
            raise ValueError(f"Expected one row per target for {key}.")
        records.append({"network": key, "mean_mae": group.mae.to_numpy().mean(),
                        "min_recall": group.recall.to_numpy().min(),
                        "max_fpr": group.fpr.to_numpy().max()})
    return pd.DataFrame(records)


def choose(triples, cap, allowance):
    ranked = triples.sort_values(["mean_mae", "network"], kind="stable")
    unconstrained = ranked.iloc[0]["network"]
    feasible = ranked.loc[ranked.max_fpr <= cap]
    if feasible.empty:
        return {"unconstrained": unconstrained, "accuracy": None, "reliability": None,
                "feasible_count": 0, "within_allowance_count": 0}
    accuracy = feasible.iloc[0]
    near = feasible.loc[feasible.mean_mae <= (1 + allowance) * accuracy.mean_mae]
    best_recall = near.sort_values(["min_recall", "mean_mae", "network"],
                                   ascending=[False, True, True], kind="stable").iloc[0]
    return {"unconstrained": unconstrained, "accuracy": str(accuracy.network),
            "reliability": str(best_recall.network), "feasible_count": len(feasible),
            "within_allowance_count": len(near)}


def block_rows(index, cfg, interval):
    return np.flatnonzero(origin_mask(index, interval, cfg))


def season_labels(times):
    return np.array(["DJF", "MAM", "JJA", "SON"])[(times.month.to_numpy() % 12) // 3]
