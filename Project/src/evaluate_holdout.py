"""Evaluate the frozen comparison in the fourth year. Run separately from Milestone 2."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiment import (
    ALL, CLIMATE, METRICS, PANEL, ROOT, STATIONS, block_rows, design, digest, load_panel,
    predict_climatology, read_json, safe_ratio, season_labels, station_scores, summarize,
    tally, target_clock, transform, write_json,
)


def predict(state, raw, times):
    result = {k: np.empty((len(times), len(STATIONS))) for k in state["models"]}
    for j, prep in enumerate(state["preprocessing"]):
        z = transform(raw, state["n_values"], prep)
        for key, per_target in state["models"].items():
            result[key][:, j] = per_target[j].predict(z[:, state["columns"][key]])
    result[CLIMATE] = predict_climatology(state["climate_cells"], times)
    return result


def resampling_blocks(seasons, days, replicates, rng):
    """Overlapping, non-circular blocks sampled within contiguous meteorological seasons."""
    blocks = []
    for season in ["MAM", "JJA", "SON", "DJF"]:
        idx = np.flatnonzero(seasons == season)
        length, width = len(idx), 24 * days
        if length < width or np.any(np.diff(idx) != 1):
            raise ValueError("Expected one contiguous test period per season, at least one block long.")
        n_draws = (length + width - 1) // width
        starts = idx[0] + rng.integers(0, length - width + 1, size=(replicates, n_draws))
        widths = np.full(n_draws, width)
        widths[-1] = length - (n_draws - 1) * width
        blocks.append((starts, starts + widths))
    return blocks


def aggregate_totals(totals):
    """Input has shape (replicate, station, statistic). Reductions retain all 12 stations."""
    errors, observed, events, negatives, true_pos, false_pos = np.moveaxis(totals, -1, 0)
    return np.column_stack((safe_ratio(errors, observed).mean(axis=1),
                            safe_ratio(true_pos, events).min(axis=1),
                            safe_ratio(false_pos, negatives).max(axis=1)))


def boot_metrics(values, blocks):
    cumulative = np.concatenate([np.zeros_like(values[:1]), values.cumsum(axis=0)])
    reps = blocks[0][0].shape[0]
    result = np.zeros((reps, values.shape[1], values.shape[2]), dtype=float)
    # Batching keeps the one-day sensitivity check inexpensive in memory.
    for starts, ends in blocks:
        for start in range(0, reps, 32):
            batch = slice(start, start + 32)
            result[batch] += (cumulative[ends[batch]] - cumulative[starts[batch]]).sum(axis=1)
    return aggregate_totals(result)


def paired_intervals(contributions, seasons, freeze):
    cfg, roles = freeze["protocol"], freeze["roles"]
    pairs = [("unconstrained", "all_12"), ("unconstrained", "climatology")]
    if roles["accuracy"] is not None and roles["reliability"] is not None:
        pairs.insert(0, ("reliability", "accuracy"))
    results = []
    for days in cfg["bootstrap_days"]:
        rng = np.random.default_rng(np.random.SeedSequence([cfg["bootstrap_seed"], days]))
        blocks = resampling_blocks(seasons, days, cfg["bootstrap_replicates"], rng)
        required = {roles[r] for pair in pairs for r in pair}
        boot = {s: boot_metrics(contributions[s], blocks) for s in required}
        observed = {s: aggregate_totals(contributions[s].sum(axis=0)[None, :, :])[0] for s in required}
        for left, right in pairs:
            a, b = roles[left], roles[right]
            delta = boot[a] - boot[b]
            for k, metric in enumerate(METRICS):
                values = delta[:, k]
                valid = values[np.isfinite(values)]
                lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                results.append(dict(first=left, second=right, metric=metric, block_days=days,
                                    estimate=observed[a][k] - observed[b][k], ci_low=lo, ci_high=hi,
                                    valid_replicates=len(valid), requested_replicates=len(values)))
    return pd.DataFrame(results)


def run(panel, development, out):
    freeze = read_json(development / "freeze.json")
    for name, expected in freeze["evaluation_code_sha256"].items():
        if digest(ROOT / "src" / name) != expected:
            raise ValueError(f"{name} differs from the version recorded at network selection.")
    model_file = development / "frozen_models.joblib"
    if digest(model_file) != freeze["model_sha256"]:
        raise ValueError("The model bundle differs from the development freeze.")
    state = joblib.load(model_file)
    cfg = freeze["protocol"]
    pm = load_panel(panel, cfg, include_test=True)
    raw, targets, n_values, _ = design(pm, cfg, {})
    if n_values != state["n_values"] or state["stations"] != STATIONS:
        raise ValueError("Frozen feature layout or target order mismatch.")
    indices = block_rows(pm.index, cfg, cfg["test"])
    times = target_clock(pm.index[indices], cfg)
    truth = targets[indices]
    predictions = predict(state, raw[indices], times)
    seasons = season_labels(times)
    statistics, by_station = {}, []
    for key in freeze["evaluated_networks"]:
        statistics[key] = tally(truth, predictions[key], state["event_levels"], state["cuts"][key])
        for period in ["annual", "MAM", "JJA", "SON", "DJF"]:
            use = np.ones(len(times), dtype=bool) if period == "annual" else seasons == period
            totals = statistics[key][use].sum(axis=0)
            for station, total in zip(STATIONS, totals):
                by_station.append(dict(period=period, network=key, station=station, **station_scores(total)))
    table = pd.DataFrame(by_station)
    table.to_csv(out / "test_station_metrics.csv", index=False)
    annual_seasonal = pd.concat([summarize(x).assign(period=p)
                                 for p, x in table.groupby("period", sort=False)], ignore_index=True)
    annual_seasonal["meets_cap"] = annual_seasonal.max_fpr <= cfg["warning_fpr_cap"]
    annual_seasonal.to_csv(out / "test_network_metrics.csv", index=False)
    baselines = []
    for period, group in annual_seasonal.groupby("period", sort=False):
        group = group.set_index("network")
        for role, key in freeze["roles"].items():
            if key:
                baselines.append(dict(period=period, method=role, network=key,
                                      **group.loc[key, METRICS].to_dict()))
        random_metrics = group.loc[freeze["random_networks"], METRICS]
        baselines.append(dict(period=period, method="random20_median", network="20 fixed triples",
                              **random_metrics.median().to_dict()))
    pd.DataFrame(baselines).to_csv(out / "test_baselines.csv", index=False)
    paired_intervals(statistics, seasons, freeze).to_csv(out / "paired_intervals.csv", index=False)
    write_json(out / "test_protocol.json", dict(roles=freeze["roles"], choices=freeze["choices"],
               test_start=str(times[0]), test_end=str(times[-1]), test_origins=len(times),
               seasons_assigned_by="target timestamp", bootstrap_days=cfg["bootstrap_days"],
               bootstrap_replicates=cfg["bootstrap_replicates"], model_sha256=freeze["model_sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=ROOT / "runs/development")
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/final_test")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp, threadpool_limits(limits=1, user_api="blas"):
        staged = Path(temp)
        run(args.panel, args.development, staged)
        for path in sorted(staged.iterdir()):
            path.replace(args.out / path.name)
    print(f"Frozen test comparisons saved to {args.out}")


if __name__ == "__main__":
    main()
