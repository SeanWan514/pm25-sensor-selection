"""Run the development experiment. The Beijing test year is reserved for evaluate_holdout.py."""
from __future__ import annotations

import argparse
import platform
import time
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from experiment import (
    ALL, CLIMATE, METRICS, PANEL, ROOT, STATIONS, block_rows, choose, design, digest,
    fit_climatology, fit_preprocessing, load_panel, networks, predict_climatology, protocol,
    station_scores, summarize, tally, target_clock, transform, warning_threshold, write_json,
)
from plot_selection import plot_selection


def select_alpha(raw, y, index, n_values, columns, cfg):
    """Column-wise preprocessing and Gram submatrices give the same per-triple ridge fit."""
    scores, checks = [], []
    alphas = sorted(cfg["alpha_grid"])
    for fold, (start, end) in enumerate(cfg["validation_windows"], start=1):
        fit_idx = block_rows(index, cfg, [cfg["fitting"][0], start])
        val_idx = block_rows(index, cfg, [start, end])
        sums = np.zeros(len(alphas))
        for j, station in enumerate(STATIONS):
            train = fit_idx[np.isfinite(y[fit_idx, j])]
            valid = val_idx[np.isfinite(y[val_idx, j])]
            if not len(train) or not len(valid):
                raise ValueError(f"No observed training or validation labels for {station}.")
            prep = fit_preprocessing(raw[train], n_values)
            z = transform(raw[train], n_values, prep)
            zv = transform(raw[valid], n_values, prep)
            response = y[train, j]
            xbar, ybar = z.mean(axis=0), response.mean()
            centered = z - xbar
            gram = centered.T @ centered
            xy = centered.T @ (response - ybar)
            for k, cols in enumerate(columns.values()):
                g = gram[np.ix_(cols, cols)]
                rhs = xy[cols]
                eye = np.eye(len(cols))
                betas = np.column_stack([solve(g + a * eye, rhs, assume_a="pos") for a in alphas])
                pred = zv[:, cols] @ betas + (ybar - xbar[cols] @ betas)
                sums += np.abs(pred - y[valid, j, None]).mean(axis=0)
                if j == 0 and k == 0:
                    reference = Ridge(alpha=alphas[0], solver="cholesky").fit(z[:, cols], response)
                    diff = float(np.max(np.abs(reference.predict(zv[:, cols]) - pred[:, 0])))
                    if diff > 1e-7:
                        raise ArithmeticError(f"Cached and direct ridge disagree by {diff}.")
                    checks.append(dict(fold=fold, max_abs_prediction_difference=diff))
        for a, mean_mae in zip(alphas, sums / (len(columns) * len(STATIONS))):
            scores.append(dict(fold=fold, training_start=cfg["fitting"][0], validation_start=start,
                               validation_end_exclusive=end, fitting_origins=len(fit_idx),
                               validation_origins=len(val_idx), alpha=a, mean_mae=mean_mae))
        print(f"Validated fitting-year fold {fold} of {len(cfg['validation_windows'])}", flush=True)
    scores = pd.DataFrame(scores)
    averages = scores.groupby("alpha", as_index=False).mean_mae.mean()
    best = averages.sort_values(["mean_mae", "alpha"]).iloc[0].alpha
    return float(best), scores, averages, checks


def fit_candidates(raw, y, pm, cfg, columns, n_values, alpha):
    fit, cal, sel = [block_rows(pm.index, cfg, cfg[b]) for b in ("fitting", "calibration", "selection")]
    fit_dates = (pm.index >= cfg["fitting"][0]) & (pm.index < cfg["fitting"][1])
    levels = pm.loc[fit_dates].quantile(cfg["event_quantile"]).to_numpy()
    archived = pd.read_csv(ROOT / "outputs/artifacts/fitting_event_thresholds.csv", index_col="station")
    np.testing.assert_allclose(levels, archived.loc[STATIONS, "fit_p90_ug_m3"], rtol=0, atol=1e-10)
    cells = fit_climatology(pm, cfg)
    climate_cal = predict_climatology(cells, target_clock(pm.index[cal], cfg))
    climate_sel = predict_climatology(cells, target_clock(pm.index[sel], cfg))
    models = {key: [] for key in columns}
    cuts = {key: [] for key in [*columns, CLIMATE]}
    prep_by_target, rows, diagnostics = [], [], []
    for j, station in enumerate(STATIONS):
        labeled = fit[np.isfinite(y[fit, j])]
        prep = fit_preprocessing(raw[labeled], n_values)
        prep_by_target.append(prep)
        zfit = transform(raw[labeled], n_values, prep)
        zcal = transform(raw[cal], n_values, prep)
        zsel = transform(raw[sel], n_values, prep)
        for key in cuts:
            if key == CLIMATE:
                pcal, psel = climate_cal[:, j], climate_sel[:, j]
            else:
                cols = columns[key]
                model = Ridge(alpha=alpha, solver="cholesky").fit(zfit[:, cols], y[labeled, j])
                models[key].append(model)
                pcal, psel = model.predict(zcal[:, cols]), model.predict(zsel[:, cols])
            cut = warning_threshold(y[cal, j], pcal, levels[j], cfg["warning_fpr_cap"])
            cuts[key].append(cut)
            for block, indices, pred in [("calibration", cal, pcal), ("selection", sel, psel)]:
                total = tally(y[indices, j], pred, levels[j], cut).sum(axis=0)
                rows.append(dict(block=block, network=key, station=station, event_cut=levels[j],
                                 warning_cut=cut, **station_scores(total)))
        diagnostics.append(dict(station=station, training_origins=len(fit),
                                observed_fitting_targets=len(labeled), fitting_event_cut=levels[j]))
    state = dict(stations=STATIONS, n_values=n_values, preprocessing=prep_by_target, columns=columns,
                 models=models, cuts=cuts, event_levels=levels, climate_cells=cells)
    return pd.DataFrame(rows), pd.DataFrame(diagnostics), state


def run(panel, out):
    started = time.perf_counter()
    cfg = protocol()
    pm = load_panel(panel, cfg)
    groups, random_keys = networks()
    raw, y, n_values, columns = design(pm, cfg, {**groups, ALL: tuple(STATIONS)})
    alpha, folds, average, checks = select_alpha(
        raw, y, pm.index, n_values, {k: columns[k] for k in groups}, cfg)
    folds.to_csv(out / "tuning_folds.csv", index=False)
    average.to_csv(out / "tuning_summary.csv", index=False)
    rows, training, state = fit_candidates(raw, y, pm, cfg, columns, n_values, alpha)
    rows.to_csv(out / "station_metrics.csv", index=False)
    training.to_csv(out / "training_counts.csv", index=False)
    summary = pd.concat([summarize(part).assign(block=block)
                         for block, part in rows.groupby("block", sort=False)], ignore_index=True)
    summary["fixed_random"] = summary.network.isin(random_keys)
    summary["meets_cap"] = summary.max_fpr <= cfg["warning_fpr_cap"]
    summary.to_csv(out / "network_metrics.csv", index=False)
    selection = summary.loc[summary.block == "selection"].set_index("network")
    triples = selection.loc[list(groups)].reset_index()
    if not np.isfinite(triples[METRICS]).all().all():
        raise ValueError("An annual selection metric is undefined. Check station event availability.")
    # Both choices obey the annual FPR cap. The reliability rule also limits excess MAE.
    choices = choose(triples, cfg["warning_fpr_cap"], cfg["mae_allowance"])
    roles = {k: choices[k] for k in ["accuracy", "reliability", "unconstrained"]}
    roles.update({"all_12": ALL, "climatology": CLIMATE})
    keep = list(dict.fromkeys([s for s in roles.values() if s] + random_keys))
    # The evaluation bundle retains only the networks specified for the held-out comparison.
    for name in ["models", "columns", "cuts"]:
        state[name] = {k: v for k, v in state[name].items() if k in keep}
    joblib.dump(state, out / "frozen_models.joblib", compress=3)
    summary_rows = []
    for label, key in roles.items():
        if key is not None:
            summary_rows.append(dict(method=label, network=key, **selection.loc[key, METRICS].to_dict()))
    random_metrics = selection.loc[random_keys, METRICS]
    for stat, values in [("median", random_metrics.median()), ("min", random_metrics.min()),
                         ("max", random_metrics.max())]:
        summary_rows.append(dict(method=f"random20_{stat}", network="20 fixed triples", **values.to_dict()))
    pd.DataFrame(summary_rows).to_csv(out / "baseline_comparison.csv", index=False)
    plot_selection(triples, choices, cfg, out / "selection_tradeoff.pdf")
    elapsed = time.perf_counter() - started
    freeze = dict(protocol=cfg, selected_alpha=alpha, choices=choices, roles=roles,
                  random_networks=random_keys, evaluated_networks=keep,
                  development_end_exclusive=cfg["test"][0], test_year_scored=False,
                  model_sha256=digest(out / "frozen_models.joblib"),
                  evaluation_code_sha256={name: digest(ROOT / "src" / name) for name in
                                          ["milestone1.py", "experiment.py", "evaluate_holdout.py"]})
    write_json(out / "freeze.json", freeze)
    write_json(out / "run_info.json",
               dict(python=platform.python_version(), platform=platform.system() + " " + platform.machine(),
                    packages={name: metadata.version(name) for name in
                              ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn",
                               "joblib", "threadpoolctl"]}, elapsed_seconds=elapsed, blas_threads=1,
                    candidate_fits=len(groups)*len(STATIONS), all_station_reference_fits=len(STATIONS),
                    fold_equivalence_checks=checks, last_development_measurement=str(pm.index[-1])))
    print(f"Selected alpha {alpha:g}. Feasible triples: {choices['feasible_count']}/{len(groups)}. "
          f"Development elapsed: {elapsed:.1f} s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/development")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # An interrupted fit leaves the preceding completed run in place.
    with TemporaryDirectory(dir=args.out) as temp, threadpool_limits(limits=1, user_api="blas"):
        staged = Path(temp)
        run(args.panel, staged)
        files = sorted(staged.iterdir(), key=lambda p: p.name == "freeze.json")
        for path in files:
            path.replace(args.out / path.name)
    print(f"Outputs saved to {args.out}")


if __name__ == "__main__":
    main()
