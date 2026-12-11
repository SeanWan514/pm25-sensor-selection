"""Score coordinate-selected triples on the same test year as the primary analysis."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_holdout import predict
from experiment import (
    PANEL, ROOT, STATIONS, block_rows, design, digest, load_panel, networks,
    read_json, station_scores, summarize, tally, target_clock, write_json,
)
from milestone2 import fit_candidates


COORDINATES = ROOT / "data/metadata/station_coordinates.csv"
DEVELOPMENT = ROOT / "runs/development"
FINAL_TEST = ROOT / "runs/final_test"
EARTH_RADIUS_KM = 6371.0088
DISTANCE_DECIMALS = 9


def rank_by_coverage(groups: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """Rank triples by worst distance to a live site, then by mean distance.

    Flag every network sharing the best rounded maximum and mean distances.
    """
    coordinates = pd.read_csv(COORDINATES).set_index("station", verify_integrity=True)
    if set(coordinates.index) != set(STATIONS):
        raise ValueError("Expected coordinates for all 12 monitoring stations.")
    lon, lat = coordinates.loc[STATIONS, ["longitude", "latitude"]].to_numpy(dtype=float).T
    if not np.all((np.abs(lon) <= 180) & (np.abs(lat) <= 90)):
        raise ValueError("Expected finite longitude and latitude in degrees.")

    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    # Compute great-circle distances with the haversine formula.
    half_chord = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    distances = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))
    station_indices = {station: i for i, station in enumerate(STATIONS)}
    rows = []
    for network, live in groups.items():
        live_indices = [station_indices[station] for station in live]
        nearest = distances[:, live_indices].min(axis=1)
        rows.append({
            "network": network,
            "max_distance_km": nearest.max(),
            "mean_distance_km": nearest.mean(),
            "farthest_site": STATIONS[nearest.argmax()],
        })

    ranking = pd.DataFrame(rows)
    # Round only for tie detection. Keep the measured distances in the output.
    ranking["max_key"] = ranking["max_distance_km"].round(DISTANCE_DECIMALS)
    ranking["mean_key"] = ranking["mean_distance_km"].round(DISTANCE_DECIMALS)
    ranking = ranking.sort_values(["max_key", "mean_key", "network"], ignore_index=True)
    best = ranking.iloc[0]
    ranking["geographic_tie"] = (
        ranking["max_key"].eq(best["max_key"]) & ranking["mean_key"].eq(best["mean_key"])
    )
    return ranking.drop(columns=["max_key", "mean_key"])


def run(output: Path) -> None:
    """Fit and calibrate geographic candidates before reading the test outcomes."""
    freeze_path = DEVELOPMENT / "freeze.json"
    freeze = read_json(freeze_path)
    cfg = freeze["protocol"]
    candidates, _ = networks()
    ranking = rank_by_coverage(candidates)
    tied = ranking.loc[ranking["geographic_tie"]]
    groups = {network: candidates[network] for network in tied["network"]}

    development = load_panel(PANEL, cfg)
    raw, targets, n_values, columns = design(development, cfg, groups)
    _, _, state = fit_candidates(
        raw, targets, development, cfg, columns, n_values, freeze["selected_alpha"]
    )

    panel = load_panel(PANEL, cfg, include_test=True)
    raw, targets, _, _ = design(panel, cfg, {})
    rows = block_rows(panel.index, cfg, cfg["test"])
    times = target_clock(panel.index[rows], cfg)
    observations = targets[rows]
    forecasts = predict(state, raw[rows], times)

    # Compare denominators with the primary test so differences reflect the networks.
    test_record = read_json(FINAL_TEST / "test_protocol.json")
    if (
        test_record["model_sha256"] != freeze["model_sha256"]
        or test_record["test_origins"] != len(rows)
        or test_record["test_start"] != str(times[0])
        or test_record["test_end"] != str(times[-1])
    ):
        raise ValueError("Run milestone3.py to regenerate a consistent freeze and test run.")
    reference = pd.read_csv(FINAL_TEST / "test_station_metrics.csv")
    use = reference["period"].eq("annual") & reference["network"].eq(freeze["roles"]["accuracy"])
    count_columns = ["n_observed", "events", "non_events"]
    expected_counts = reference.loc[use].set_index("station")[count_columns].loc[STATIONS]

    records = []
    for network in groups:
        totals = tally(
            observations, forecasts[network], state["event_levels"], state["cuts"][network]
        ).sum(axis=0)
        for j, (station, total) in enumerate(zip(STATIONS, totals)):
            records.append({
                "network": network,
                "station": station,
                "event_cut": state["event_levels"][j],
                "warning_cut": state["cuts"][network][j],
                **station_scores(total),
            })

    stations = pd.DataFrame(records)
    extrema = []
    for network, group in stations.groupby("network", sort=False):
        pd.testing.assert_frame_equal(group.set_index("station")[count_columns], expected_counts)
        extrema.append({
            "network": network,
            "weakest_site": group.loc[group["recall"].idxmin(), "station"],
            "highest_fpr_site": group.loc[group["fpr"].idxmax(), "station"],
        })

    summary = summarize(stations).merge(
        tied.drop(columns="geographic_tie"), on="network", validate="one_to_one"
    ).merge(pd.DataFrame(extrema), on="network", validate="one_to_one")
    summary["meets_cap"] = summary["max_fpr"] <= cfg["warning_fpr_cap"]

    ranking.to_csv(output / "candidate_distances.csv", index=False)
    stations.to_csv(output / "test_station_metrics.csv", index=False)
    summary.to_csv(output / "test_network_metrics.csv", index=False)
    write_json(output / "protocol.json", {
        "analysis": "Geographic follow-up on the historical test year used in Milestone 3",
        "coordinates": str(COORDINATES.relative_to(ROOT)),
        "coordinate_sources": ["10.3390/su14095104 (Table 1)", "10.5194/acp-22-11089-2022 (Table S1)"],
        "coordinates_sha256": digest(COORDINATES),
        "development_freeze_sha256": digest(freeze_path),
        "selection_rule": "Minimize maximum, then mean, nearest-live-site distance over all 12 targets.",
        "earth_radius_km": EARTH_RADIUS_KM,
        "distance_tie_decimals": DISTANCE_DECIMALS,
        "candidate_count": len(ranking),
        "tied_networks": list(groups),
        "ridge_alpha": freeze["selected_alpha"],
        "fitting": cfg["fitting"],
        "calibration": cfg["calibration"],
        "test": cfg["test"],
        "test_origins": len(rows),
        "observed_station_hours": int(expected_counts["n_observed"].sum()),
        "annual_fpr_benchmark": cfg["warning_fpr_cap"],
    })
    print(summary[["network", "mean_mae", "min_recall", "max_fpr"]].to_string(
        index=False, formatters={
            "mean_mae": "{:.2f}".format,
            "min_recall": "{:.2%}".format,
            "max_fpr": "{:.2%}".format,
        }
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/geographic_benchmark")
    args = parser.parse_args()
    if not (DEVELOPMENT / "freeze.json").is_file() or not (FINAL_TEST / "test_protocol.json").is_file():
        parser.error("Run python src/milestone3.py before the geographic benchmark.")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp, threadpool_limits(limits=1, user_api="blas"):
        staged = Path(temp)
        run(staged)
        for path in sorted(staged.iterdir()):
            path.replace(args.out / path.name)
    print(f"Geographic benchmark saved to {args.out}")


if __name__ == "__main__":
    main()
