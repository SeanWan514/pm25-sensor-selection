"""Run three retrospective checks on the frozen MS3 comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_holdout import aggregate_totals, boot_metrics, predict, resampling_blocks
from experiment import (
    METRICS, PANEL, ROOT, STATIONS, block_rows, design, digest, load_panel,
    read_json, season_labels, station_scores, tally, target_clock,
    warning_threshold, write_json,
)
from holdout_diagnostics import ROLES, selected_forecasts, shunyi_episodes, verify_station_scores


SEASONS = ("MAM", "JJA", "SON", "DJF")
PRIOR_HOURS = {"unpooled": 0, "168": 168, "720": 720, "annual": np.inf}


def budget_cutoff(negative_scores, budget):
    """Use a strict greater-than cutoff with at most budget false positives.

    Tied scores at the cutoff can leave some of the budget unused.
    """
    if not len(negative_scores) or not 0 <= budget <= len(negative_scores):
        raise ValueError("A matched budget needs observed non-events and a valid count.")
    boundary = len(negative_scores) - budget - 1
    if boundary < 0:
        return -np.inf
    return float(np.partition(negative_scores, boundary)[boundary])


def matched_warnings(truth, forecasts, event_levels, annual_cuts):
    annual = {role: tally(truth, forecasts[role], event_levels, annual_cuts[role])
              for role in ROLES}
    negative = np.isfinite(truth) & (truth <= event_levels)
    budgets = (negative & (forecasts["accuracy"] > annual_cuts["accuracy"])).sum(axis=0)
    matched = np.array([budget_cutoff(forecasts["reliability"][negative[:, j], j], budget)
                        for j, budget in enumerate(budgets)])
    matched_stats = tally(truth, forecasts["reliability"], event_levels, matched)
    a, r, m = [scores.sum(axis=0) for scores in
               (annual["accuracy"], annual["reliability"], matched_stats)]
    rows = []
    for j, station in enumerate(STATIONS):
        a_site, r_site, m_site = (station_scores(values[j]) for values in (a, r, m))
        if m_site["fp"] > budgets[j]:
            raise AssertionError(f"{station} exceeded its matched false-alarm budget.")
        rows.append({
            "station": station, "events": a_site["events"], "non_events": a_site["non_events"],
            "accuracy_tp": a_site["tp"], "accuracy_fp_budget": int(budgets[j]),
            "accuracy_recall": a_site["recall"],
            "reliability_tp_frozen": r_site["tp"], "reliability_fp_frozen": r_site["fp"],
            "reliability_recall_frozen": r_site["recall"],
            "reliability_tp_matched": m_site["tp"], "reliability_fp_matched": m_site["fp"],
            "reliability_recall_matched": m_site["recall"],
            "reliability_matched_cutoff_ug_m3": matched[j],
        })
    return pd.DataFrame(rows), {**annual_cuts, "reliability": matched}, annual


def joint_bootstrap(annual, seasons, protocol, archived):
    days = 7
    rng = np.random.default_rng(np.random.SeedSequence([protocol["bootstrap_seed"], days]))
    blocks = resampling_blocks(seasons, days, protocol["bootstrap_replicates"], rng)
    stats = {role: boot_metrics(annual[role], blocks) for role in ROLES}
    a, r = (stats[role] for role in ROLES)
    valid = np.isfinite(a).all(axis=1) & np.isfinite(r).all(axis=1)
    a, r = a[valid], r[valid]
    if not len(a):
        raise ValueError("The paired bootstrap produced no valid evaluations.")
    reference = archived.loc[(archived["first"] == "reliability")
                             & (archived["second"] == "accuracy")
                             & (archived["block_days"] == days)].set_index("metric")
    np.testing.assert_allclose(np.quantile(r - a, [.025, .975], axis=0).T,
                               reference.loc[METRICS, ["ci_low", "ci_high"]], atol=1e-10)
    draws = pd.DataFrame({"replicate": np.flatnonzero(valid) + 1})
    for role, result in zip(ROLES, (a, r)):
        for j, metric in enumerate(METRICS):
            draws[f"{role}_{metric}"] = result[:, j]
    draws["min_recall_improves"] = r[:, 1] > a[:, 1]
    draws["mae_within_allowance"] = r[:, 0] <= a[:, 0] * (1 + protocol["mae_allowance"])
    draws["max_fpr_within_cap"] = r[:, 2] <= protocol["warning_fpr_cap"]
    tests = ["min_recall_improves", "mae_within_allowance", "max_fpr_within_cap"]
    draws["all_three"] = draws[tests].all(axis=1)
    site = STATIONS.index("Changping")
    intervals = []
    for role in ROLES:
        values = annual[role][:, site:site + 1, :]
        sampled = boot_metrics(values, blocks)[valid, 2]
        estimate = aggregate_totals(values.sum(axis=0, keepdims=True))[0, 2]
        lo, hi = np.quantile(sampled, [.025, .975])
        draws[f"{role}_changping_fpr"] = sampled
        intervals.append({"role": role, "station": "Changping", "fpr": estimate,
                          "ci_low": lo, "ci_high": hi})
    summary = draws[tests + ["all_three"]].sum().rename("replicates_met").rename_axis("criterion").reset_index()
    summary["valid_replicates"] = len(draws)
    summary["requested_replicates"] = len(valid)
    summary["fraction"] = summary["replicates_met"] / len(draws)
    return draws, summary, pd.DataFrame(intervals)


def seasonal_estimates(truth, forecasts, seasons, event_levels, annual_cuts, cap):
    counts, estimates = {}, {}
    negative = np.isfinite(truth) & (truth <= event_levels)
    for role in ROLES:
        baseline = annual_cuts[role]
        reconstructed = [warning_threshold(truth[:, j], forecasts[role][:, j],
                                           event_levels[j], cap)
                         for j in range(len(STATIONS))]
        np.testing.assert_allclose(reconstructed, baseline, rtol=0, atol=1e-8)
        rows, n = [], []
        for season in SEASONS:
            mask = negative & (seasons == season)[:, None]
            n.append(mask.sum(axis=0))
            rows.append([np.quantile(forecasts[role][mask[:, j], j], 1 - cap)
                         if mask[:, j].any() else baseline[j] for j in range(len(STATIONS))])
        counts[role], estimates[role] = np.array(n), np.array(rows)
    return counts, estimates


def thresholds_for(seasons, season_cutoffs):
    positions = pd.Index(SEASONS).get_indexer(seasons)
    if (positions < 0).any():
        raise ValueError("Unrecognized season.")
    return {role: season_cutoffs[role][positions] for role in ROLES}


def metric_row(truth, forecast, event_levels, cutoff):
    totals = tally(truth, forecast, event_levels, cutoff).sum(axis=0, keepdims=True)
    return dict(zip(METRICS, aggregate_totals(totals)[0]))


def seasonal_policy(panel, state, freeze):
    """Select one common pooling strength with development outcomes only."""
    cfg = freeze["protocol"]
    pm = load_panel(panel, cfg)
    raw, targets, _, _ = design(pm, cfg, {})
    network = {role: freeze["roles"][role] for role in ROLES}
    state = {**state, "models": {key: state["models"][key] for key in network.values()}}
    annual = {role: np.asarray(state["cuts"][key]) for role, key in network.items()}
    blocks = []
    for stage in ("calibration", "selection"):
        use = block_rows(pm.index, cfg, cfg[stage])
        times = target_clock(pm.index[use], cfg)
        predicted = predict(state, raw[use], times)
        blocks.append((targets[use], {role: predicted[key] for role, key in network.items()},
                       season_labels(times)))

    cal, selection = blocks
    events, cap = state["event_levels"], cfg["warning_fpr_cap"]
    cal_truth, cal_forecasts, cal_seasons = cal
    n, q = seasonal_estimates(cal_truth, cal_forecasts, cal_seasons, events, annual, cap)
    truth, forecast, seasons = selection
    winter = seasons == "DJF"
    cutoffs, rows = {}, []
    for candidate, prior in PRIOR_HOURS.items():
        cutoffs[candidate] = {}
        row = {"policy": candidate}
        for role in ROLES:
            weight = np.divide(n[role], n[role] + prior, out=np.zeros_like(n[role], dtype=float),
                               where=n[role] > 0)
            cutoffs[candidate][role] = annual[role] + weight * (q[role] - annual[role])
        cutoff = thresholds_for(seasons, cutoffs[candidate])
        for role in ROLES:
            annual_metrics = metric_row(truth, forecast[role], events, cutoff[role])
            winter_metrics = metric_row(truth[winter], forecast[role][winter], events, cutoff[role][winter])
            for name in ("min_recall", "max_fpr"):
                row[f"{role}_annual_{name}"] = annual_metrics[name]
                row[f"{role}_winter_{name}"] = winter_metrics[name]
        row["worst_winter_excess_fpr"] = max(0, max(row[f"{role}_winter_max_fpr"] for role in ROLES) - cap)
        row["lowest_winter_recall"] = min(row[f"{role}_winter_min_recall"] for role in ROLES)
        rows.append(row)

    chosen = min(rows, key=lambda row: (row["worst_winter_excess_fpr"], -row["lowest_winter_recall"],
                                        -PRIOR_HOURS[row["policy"]]))["policy"]
    selected_cuts = cutoffs[chosen]
    station_rows = [{"role": role, "season": season, "station": station,
                     "calibration_non_events": int(n[role][i, j]), "annual_cutoff": annual[role][j],
                     "unpooled_seasonal_cutoff": q[role][i, j], "selected_cutoff": selected_cuts[role][i, j]}
                    for role in ROLES for i, season in enumerate(SEASONS) for j, station in enumerate(STATIONS)]
    return chosen, selected_cuts, annual, pd.DataFrame(rows), pd.DataFrame(station_rows)


def score_seasonal_test(truth, forecasts, events, annual_cuts, seasonal_cuts, seasons, cap):
    rows, summary = [], []
    for policy, cutoffs in (("annual", annual_cuts), ("seasonal", seasonal_cuts)):
        for role in ROLES:
            stats = tally(truth, forecasts[role], events, cutoffs[role])
            for period in ("annual", *SEASONS):
                totals = (stats if period == "annual" else stats[seasons == period]).sum(axis=0)
                frame = pd.DataFrame([station_scores(row) for row in totals], index=STATIONS)
                keys = {"policy": policy, "role": role, "period": period}
                summary.append({**keys, **dict(zip(METRICS, aggregate_totals(totals[None])[0])),
                                "sites_above_fpr_cap": int((frame["fpr"] > cap).sum()),
                                "lowest_recall_station": frame["recall"].idxmin() if frame["recall"].notna().all() else None,
                                "highest_fpr_station": frame["fpr"].idxmax() if frame["fpr"].notna().all() else None})
                rows.append(frame.rename_axis("station").reset_index().assign(**keys))
    return pd.DataFrame(summary), pd.concat(rows, ignore_index=True)


def episode_warnings(hourly, forecasts, policies):
    summaries, leads = [], []
    for name, cutoffs in policies.items():
        warnings = {f"warn_{role}": (forecasts[role] > cutoffs[role]).ravel() for role in ROLES}
        scored = hourly.assign(**warnings)
        episodes, counts = shunyi_episodes(scored)
        summaries.append(counts.assign(policy=name))
        site = scored.loc[scored.station == "Shunyi"].set_index("target_time")
        for episode in episodes.itertuples():
            first = episode.onset
            early = site.loc[first:episode.last_observed_high].iloc[:episode.eligible_advance_targets]
            row = {"policy": name, "onset": first}
            for role in ROLES:
                origin = early.loc[early[f"warn_{role}"], "forecast_origin"].min()
                row[f"first_warning_lead_{role}_hours"] = (first - origin).total_seconds() / 3600
            leads.append(row)
    return pd.concat(summaries, ignore_index=True), pd.DataFrame(leads)


def run(out):
    development = ROOT / "runs/development"
    test = ROOT / "runs/final_test"
    bundle = development / "frozen_models.joblib"
    freeze = read_json(development / "freeze.json")
    cfg = freeze["protocol"]
    record = read_json(test / "test_protocol.json")
    if digest(bundle) != freeze["model_sha256"] or record["model_sha256"] != freeze["model_sha256"]:
        raise ValueError("The archived test run and development freeze must share the same model bundle.")
    for file, expected in freeze["evaluation_code_sha256"].items():
        if digest(ROOT / "src" / file) != expected:
            raise ValueError(f"{file} differs from the frozen evaluator.")
    state = joblib.load(bundle)

    chosen, season_cuts, annual_cuts, tuning, cutoffs = seasonal_policy(PANEL, state, freeze)
    tuning["selected"] = tuning["policy"] == chosen
    tuning.to_csv(out / "seasonal_selection.csv", index=False)
    cutoffs.to_csv(out / "seasonal_cutoffs.csv", index=False)
    forecast_file = test / "selected_forecasts.csv.gz"
    write_json(out / "protocol.json", {
        "analysis": "Retrospective MS3 robustness checks",
        "model_sha256": freeze["model_sha256"],
        "held_out_forecasts_sha256": digest(forecast_file),
        "matched_budget": "Per station, the observed accuracy-network false-positive count on the test year. Strict thresholds with ties stay at or below the budget.",
        "bootstrap": {"days": 7, "seed": cfg["bootstrap_seed"], "replicates": cfg["bootstrap_replicates"],
                      "mae_relative_allowance": cfg["mae_allowance"], "max_fpr_cap": cfg["warning_fpr_cap"]},
        "seasonal_policy": {"selected": chosen, "prior_non_event_hours": None if chosen == "annual" else PRIOR_HOURS[chosen],
                            "calibration": cfg["calibration"], "selection": cfg["selection"],
                            "objective": "Minimize the largest winter FPR excess over 10% across both networks, then favor higher lowest winter recall and stronger pooling."},
    })

    hourly = pd.read_csv(forecast_file, parse_dates=["target_time", "forecast_origin"],
                         dtype={"is_event": "boolean"})
    independent = selected_forecasts(development)
    pd.testing.assert_frame_equal(hourly, independent, atol=1e-8, rtol=0)
    verify_station_scores(hourly, pd.read_csv(test / "test_station_metrics.csv"), freeze["roles"])
    truth = hourly["observed_pm25"].to_numpy().reshape(-1, len(STATIONS))
    forecast = {role: hourly[f"forecast_{role}"].to_numpy().reshape(truth.shape) for role in ROLES}
    seasons = season_labels(pd.DatetimeIndex(hourly["target_time"].drop_duplicates()))
    events, cap = state["event_levels"], cfg["warning_fpr_cap"]
    matched, matched_cuts, annual = matched_warnings(truth, forecast, events, annual_cuts)
    draws, summary, changping = joint_bootstrap(annual, seasons, cfg, pd.read_csv(test / "paired_intervals.csv"))
    seasonal = thresholds_for(seasons, season_cuts)
    results, stations = score_seasonal_test(truth, forecast, events, annual_cuts, seasonal, seasons, cap)
    episodes, leads = episode_warnings(hourly, forecast,
                                        {"annual": annual_cuts, "matched": matched_cuts, "seasonal": seasonal})
    for name, frame in {
        "matched_false_alarms": matched, "joint_bootstrap_draws": draws, "joint_bootstrap_summary": summary,
        "changping_intervals": changping, "seasonal_test_metrics": results, "seasonal_station_scores": stations,
        "shunyi_warnings": episodes, "shunyi_episode_leads": leads,
    }.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(f"Seasonal pooling policy selected on development data: {chosen}")
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ms3_robustness")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp, threadpool_limits(limits=1, user_api="blas"):
        staged = Path(temp)
        run(staged)
        for path in sorted(staged.iterdir()):
            path.replace(args.out / path.name)
    print(f"Robustness results saved to {args.out}")


if __name__ == "__main__":
    main()
