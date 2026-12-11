"""Audit frozen test scores and distinguish Shunyi's event-hours from episode warnings."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiment import PANEL, STATIONS, block_rows, digest, load_panel, read_json, season_labels, target_clock
from milestone1 import make_features


ROLES = ("accuracy", "reliability")
COUNT_COLUMNS = ["n_observed", "events", "non_events", "tp", "fp", "fn", "tn"]
RATE_COLUMNS = ["mae", "recall", "fpr"]


def selected_forecasts(development: Path, panel_path: Path = PANEL) -> pd.DataFrame:
    """Make an independent forecast using features built from just the three live sites."""
    freeze = read_json(development / "freeze.json")
    model_path = development / "frozen_models.joblib"
    if digest(model_path) != freeze["model_sha256"]:
        raise ValueError("Frozen model checksum mismatch.")
    state = joblib.load(model_path)
    cfg = freeze["protocol"]
    pm = load_panel(panel_path, cfg, include_test=True)
    origins = pm.index[block_rows(pm.index, cfg, cfg["test"])]
    times = target_clock(origins, cfg)
    n_lags = len(cfg["lags_hours"])
    index = pd.MultiIndex.from_product([times, STATIONS], names=["target_time", "station"])
    result = pd.DataFrame(index=index)
    result["forecast_origin"] = origins.repeat(len(STATIONS))
    result["season"] = np.repeat(season_labels(times), len(STATIONS))
    result["observed_pm25"] = pm.loc[times, STATIONS].to_numpy().ravel()
    result["event_threshold"] = np.tile(state["event_levels"], len(times))
    result["is_event"] = result.observed_pm25.gt(result.event_threshold).astype("boolean")
    result.loc[result.observed_pm25.isna(), "is_event"] = pd.NA

    for role in ROLES:
        key = freeze["roles"][role]
        sites = key.split("+")
        frame, values, flags, clock = make_features(pm.loc[:, sites], sites, cfg)
        raw = frame.loc[origins, values].to_numpy()
        passthrough = frame.loc[origins, flags + clock].to_numpy()
        # Milestone 2 fit each concentration's transformation independently. Look up
        # the three feeds' fitted parameters in the archived full-panel column order.
        positions = np.array([STATIONS.index(site) * n_lags + k for site in sites for k in range(n_lags)])
        columns = np.r_[positions, positions + state["n_values"],
                        2 * state["n_values"] + np.arange(len(clock))]
        np.testing.assert_array_equal(columns, state["columns"][key])
        forecasts = np.empty((len(origins), len(STATIONS)))
        for j, (imputer, scaler) in enumerate(state["preprocessing"]):
            filled = np.where(np.isnan(raw), imputer.statistics_[positions], raw)
            scaled = (filled - scaler.mean_[positions]) / scaler.scale_[positions]
            forecasts[:, j] = state["models"][key][j].predict(np.column_stack([scaled, passthrough]))
        result[f"forecast_{role}"] = forecasts.ravel()
        result[f"cutoff_{role}"] = np.tile(state["cuts"][key], len(times))
        result[f"warn_{role}"] = result[f"forecast_{role}"] > result[f"cutoff_{role}"]
    return result.reset_index()


def verify_station_scores(hourly: pd.DataFrame, scores: pd.DataFrame, roles: dict) -> None:
    """Check every method's denominators and independently rescore both selected networks."""
    observed = hourly.dropna(subset=["observed_pm25"])
    for period, group in scores.groupby("period", sort=False):
        subset = observed if period == "annual" else observed.loc[observed.season == period]
        event = subset["is_event"].to_numpy(dtype=bool)
        expected = subset.groupby("station").agg(n_observed=("is_event", "size"), events=("is_event", "sum"))
        expected["non_events"] = expected.n_observed - expected.events
        denominators = ["n_observed", "events", "non_events"]
        np.testing.assert_array_equal(group[denominators], expected.loc[group.station, denominators])
        for role in ROLES:
            warned = subset[f"warn_{role}"].to_numpy()
            work = subset.assign(abs_error=(subset[f"forecast_{role}"] - subset.observed_pm25).abs(),
                                 tp=event & warned, fp=~event & warned)
            check = expected.join(work.groupby("station").agg(
                tp=("tp", "sum"), fp=("fp", "sum"), mae=("abs_error", "mean")))
            check["fn"] = check.events - check.tp
            check["tn"] = check.non_events - check.fp
            check["recall"] = check.tp / check.events.where(check.events > 0)
            check["fpr"] = check.fp / check.non_events.where(check.non_events > 0)
            archived = group.loc[group.network == roles[role]].set_index("station").loc[check.index]
            np.testing.assert_array_equal(check[COUNT_COLUMNS], archived[COUNT_COLUMNS])
            np.testing.assert_allclose(check[RATE_COLUMNS].to_numpy(dtype=float, na_value=np.nan),
                                       archived[RATE_COLUMNS], rtol=0, atol=1e-8, equal_nan=True)


def paired_counts(measure: str, accuracy, reliability) -> dict:
    a, r = np.asarray(accuracy, dtype=bool), np.asarray(reliability, dtype=bool)
    return dict(measure=measure, eligible=len(a), accuracy=int(a.sum()), reliability=int(r.sum()),
                both=int((a & r).sum()), accuracy_only=int((a & ~r).sum()),
                reliability_only=int((~a & r).sum()), neither=int((~a & ~r).sum()))


def shunyi_episodes(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A confirmed onset follows an observed non-event by exactly one hour."""
    site = hourly.loc[hourly.station == "Shunyi"].sort_values("target_time").reset_index(drop=True)
    if not site.target_time.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Episode detection needs the complete hourly test timeline.")
    high = site.is_event.fillna(False).to_numpy(dtype=bool)
    low = site.observed_pm25.notna().to_numpy() & ~high
    new_run = high & ~np.r_[False, high[:-1]]
    run_ids = new_run.cumsum()
    records = []
    for _, run in site.loc[high].groupby(run_ids[high], sort=False):
        first = run.index[0]
        if first == 0 or not low[first - 1]:
            continue
        onset = run.target_time.iloc[0]
        early = run.loc[run.forecast_origin < onset]
        row = dict(onset=onset, last_observed_high=run.target_time.iloc[-1],
                   observed_high_hours=len(run), eligible_advance_targets=len(early))
        for role in ROLES:
            row[f"exact_{role}"] = bool(run[f"warn_{role}"].iloc[0])
            row[f"advance_{role}"] = bool(early[f"warn_{role}"].any())
        records.append(row)
    columns = ["onset", "last_observed_high", "observed_high_hours", "eligible_advance_targets",
               "exact_accuracy", "advance_accuracy", "exact_reliability", "advance_reliability"]
    episodes = pd.DataFrame.from_records(records, columns=columns)
    rows = []
    for name, mask in [("event_hours", high), ("non_event_hours", low)]:
        rows.append(paired_counts(name, site.loc[mask, "warn_accuracy"], site.loc[mask, "warn_reliability"]))
    for name, prefix in [("exact_onsets", "exact"), ("episodes_warned_in_advance", "advance")]:
        rows.append(paired_counts(name, episodes[f"{prefix}_accuracy"], episodes[f"{prefix}_reliability"]))
    return episodes, pd.DataFrame(rows)
