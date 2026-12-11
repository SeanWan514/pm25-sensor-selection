"""Rebuild the study from its bundled inputs and check the published results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
INPUTS = (
    "config.json",
    "design.json",
    "data/raw/beijing+multi+site+air+quality+data.zip",
    "data/metadata/station_coordinates.csv",
)
STAGES = (
    "src/milestone3.py",
    "src/ms3_robustness.py",
    "src/geographic_benchmark.py",
)
PUBLISHED_RESULTS = (
    "runs/development/baseline_comparison.csv",
    "runs/development/network_metrics.csv",
    "runs/development/station_metrics.csv",
    "runs/development/training_counts.csv",
    "runs/development/tuning_folds.csv",
    "runs/development/tuning_summary.csv",
    "runs/final_test/paired_intervals.csv",
    "runs/final_test/selected_forecasts.csv.gz",
    "runs/final_test/shunyi_episodes.csv",
    "runs/final_test/shunyi_paired_counts.csv",
    "runs/final_test/test_baselines.csv",
    "runs/final_test/test_network_metrics.csv",
    "runs/final_test/test_station_metrics.csv",
    "runs/geographic_benchmark/candidate_distances.csv",
    "runs/geographic_benchmark/test_network_metrics.csv",
    "runs/geographic_benchmark/test_station_metrics.csv",
    "runs/ms3_robustness/changping_intervals.csv",
    "runs/ms3_robustness/joint_bootstrap_draws.csv",
    "runs/ms3_robustness/joint_bootstrap_summary.csv",
    "runs/ms3_robustness/matched_false_alarms.csv",
    "runs/ms3_robustness/seasonal_cutoffs.csv",
    "runs/ms3_robustness/seasonal_selection.csv",
    "runs/ms3_robustness/seasonal_station_scores.csv",
    "runs/ms3_robustness/seasonal_test_metrics.csv",
    "runs/ms3_robustness/shunyi_episode_leads.csv",
    "runs/ms3_robustness/shunyi_warnings.csv",
)
DATA_CHECKS = 19
DIRECT_REFITS = 24
RELATIVE_TOLERANCE = 1e-10
ABSOLUTE_TOLERANCE = 1e-9

# Missing episode lead times make these whole-hour columns read as floats.
EXACT_FLOAT_COLUMNS = {
    "alpha",
    "first_warning_lead_accuracy_hours",
    "first_warning_lead_reliability_hours",
}


def stage_inputs(project: Path, rebuild: Path) -> None:
    """Start with source, tests and inputs in an otherwise empty directory."""
    for directory in ("src", "tests"):
        shutil.copytree(
            project / directory,
            rebuild / directory,
            ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"),
        )
    for relative in INPUTS:
        destination = rebuild / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / relative, destination)


def read_result(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, float_precision="round_trip")
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error


def compare_result(project: Path, rebuild: Path, relative: str) -> None:
    """Compare ordered table contents and identify the first mismatch."""
    published = read_result(project / relative)
    regenerated = read_result(rebuild / relative)
    if not published.columns.equals(regenerated.columns):
        raise ValueError(f"{relative}: column names or order differ.")
    if len(published) != len(regenerated):
        raise ValueError(
            f"{relative}: published {len(published):,} rows, "
            f"regenerated {len(regenerated):,}."
        )

    for column in published:
        expected = published[column]
        actual = regenerated[column]
        if expected.dtype != actual.dtype:
            raise ValueError(
                f"{relative}: column {column!r} has type {expected.dtype} "
                f"in the published file and {actual.dtype} in the rebuild."
            )
        if pd.api.types.is_float_dtype(expected) and column not in EXACT_FLOAT_COLUMNS:
            matches = np.isclose(
                actual, expected, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE,
                equal_nan=True,
            )
        else:
            matches = (expected.eq(actual) | (expected.isna() & actual.isna())).to_numpy()

        if not matches.all():
            row = int(np.flatnonzero(~matches)[0])
            raise ValueError(
                f"{relative}: data row {row + 1:,}, column {column!r}, "
                f"published {expected.iloc[row]!r}, regenerated {actual.iloc[row]!r}."
            )


def check_validation_log(rebuild: Path) -> None:
    relative = "outputs/validation_results.json"
    log = json.loads((rebuild / relative).read_text(encoding="utf-8"))
    checks = log["checks"]
    failed = [name for name, passed in checks.items() if passed is not True]
    if failed:
        raise ValueError(f"{relative}: failed checks {', '.join(failed)}.")
    if len(checks) != DATA_CHECKS or log["check_count"] != DATA_CHECKS or not log["all_passed"]:
        raise ValueError(f"{relative}: expected {DATA_CHECKS} passing data and pipeline checks.")


def verify(project: Path) -> None:
    for relative in INPUTS:
        if not (project / relative).is_file():
            raise FileNotFoundError(f"Required input is missing: {relative}")
    if not (project / "tests/test_decision_rules.py").is_file():
        raise FileNotFoundError("Required tests are missing: tests/test_decision_rules.py")
    for relative in PUBLISHED_RESULTS:
        if not (project / relative).is_file():
            raise FileNotFoundError(f"Published result is missing: {relative}")

    with TemporaryDirectory(prefix="STATS 402 verification ") as directory:
        rebuild = Path(directory)
        stage_inputs(project, rebuild)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(rebuild / "src")
        environment["MPLBACKEND"] = "Agg"
        # The direct refit checks use Python assertions.
        environment.pop("PYTHONOPTIMIZE", None)

        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=rebuild, env=environment, check=True,
        )
        for script in STAGES:
            print(f"Running {script} from bundled inputs...", flush=True)
            subprocess.run(
                [sys.executable, script], cwd=rebuild, env=environment, check=True,
            )
        check_validation_log(rebuild)
        subprocess.run(
            [sys.executable, "src/verify_development.py", "--expected-refits", str(DIRECT_REFITS)],
            cwd=rebuild, env=environment, check=True,
        )

        for relative in PUBLISHED_RESULTS:
            compare_result(project, rebuild, relative)

    print(
        f"Submission verified: {DATA_CHECKS} data and pipeline checks passed, "
        f"{DIRECT_REFITS} direct model refits agreed, "
        f"{len(PUBLISHED_RESULTS)} published result files matched."
    )


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        verify(PROJECT)
    except subprocess.CalledProcessError as error:
        step = " ".join(error.cmd[1:])
        print(f"Verification failed: {step} exited with status {error.returncode}.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
