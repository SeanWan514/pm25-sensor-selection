"""Check the two selected triples against direct Milestone 1 pipelines on development data."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiment import PANEL, ROOT, STATIONS, block_rows, digest, load_panel, read_json
from milestone1 import make_features, make_pipeline


def verify(development, panel):
    """Reproduce the selected-network fits directly and return the number checked."""
    freeze = read_json(development / "freeze.json")
    cfg = freeze["protocol"]
    pm = load_panel(panel, cfg)
    assert pm.index.max() < pd.Timestamp(cfg["test"][0])
    file = development / "frozen_models.joblib"
    assert digest(file) == freeze["model_sha256"]
    state = joblib.load(file)
    table = pd.read_csv(development / "station_metrics.csv")
    sel_table = table.loc[table.block == "selection"]
    assert (sel_table.groupby("station").n_observed.nunique() == 1).all()
    assert (sel_table.groupby("station").events.nunique() == 1).all()
    train, cal, sel = [block_rows(pm.index, cfg, cfg[b]) for b in ["fitting", "calibration", "selection"]]
    selectors = [freeze["roles"][k] for k in ["accuracy", "reliability", "unconstrained"]]
    selectors = list(dict.fromkeys(key for key in selectors if key))
    # These pipelines construct only the three specified stations' features and fit on each target's own rows.
    full, full_values, _, _ = make_features(pm, STATIONS, cfg)
    max_prediction_diff = 0.0
    n_checks = 0
    for key in selectors:
        sites = key.split("+")
        x, values, flags, calendar = make_features(pm, sites, cfg)
        assert len(values) == len(flags) == 18 and len(calendar) == 4
        for j, station in enumerate(STATIONS):
            y = pm[station].shift(-cfg["horizon_hours"]).to_numpy()
            eligible = train[np.isfinite(y[train])]
            direct = make_pipeline(values, flags, calendar, alpha=freeze["selected_alpha"])
            direct.fit(x.iloc[eligible], y[eligible])
            pcal = direct.predict(x.iloc[cal])
            psel = direct.predict(x.iloc[sel])
            impute, scale = state["preprocessing"][j]
            combined = full.iloc[sel].to_numpy(dtype=float, copy=True)
            w = len(full_values)
            combined[:, :w] = scale.transform(impute.transform(combined[:, :w]))
            saved = state["models"][key][j].predict(combined[:, state["columns"][key]])
            max_prediction_diff = max(max_prediction_diff, float(np.max(np.abs(psel - saved))))
            np.testing.assert_allclose(saved, psel, atol=1e-7, rtol=0)
            q = pm.loc[pm.index < cfg["fitting"][1], station].quantile(cfg["event_quantile"])
            cutoff = np.quantile(pcal[np.isfinite(y[cal]) & (y[cal] <= q)], 1 - cfg["warning_fpr_cap"])
            given = sel_table[(sel_table.network == key) & (sel_table.station == station)].iloc[0]
            np.testing.assert_allclose([q, cutoff], [given.event_cut, given.warning_cut], atol=1e-7, rtol=0)
            valid = np.isfinite(y[sel])
            obs, pred = y[sel][valid], psel[valid]
            event, warned = obs > q, pred > cutoff
            counts = [len(obs), event.sum(), (~event).sum(), (warned & event).sum(), (warned & ~event).sum()]
            np.testing.assert_array_equal(counts, given[["n_observed", "events", "non_events", "tp", "fp"]])
            np.testing.assert_allclose(np.mean(np.abs(obs - pred)), given.mae, atol=1e-8)
            n_checks += 1
    print(f"Verified {n_checks} network-target refits against the original pipeline.")
    print(f"Largest selection prediction discrepancy: {max_prediction_diff:.3g} µg/m³.")
    print("All methods use the same observed outcomes and event counts at each target station.")
    return n_checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=ROOT / "runs/development")
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--expected-refits", type=int, help="Fail unless this many refits agree.")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        count = verify(args.development, args.panel)
    if args.expected_refits is not None and count != args.expected_refits:
        raise SystemExit(f"Expected {args.expected_refits} refits, verified {count}.")
