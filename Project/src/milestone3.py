"""Run the Beijing six-hour PM2.5 forecasting study from the original station files."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_holdout import run as evaluate_holdout
from experiment import PANEL, ROOT, read_json
from holdout_diagnostics import selected_forecasts, shunyi_episodes, verify_station_scores


RAW = ROOT / "data/raw/beijing+multi+site+air+quality+data.zip"
DEVELOPMENT = ROOT / "runs/development"
RESULTS = ROOT / "runs/final_test"


def prepare_and_fit() -> None:
    """Prepare the hourly panel, tune ridge and select both networks before the test year."""
    print("Preparing the hourly station data...", flush=True)
    subprocess.run([sys.executable, ROOT / "src/milestone1.py", "--input", RAW],
                   cwd=ROOT, check=True)
    print("Fitting ridge models, calibrating warnings and selecting networks...", flush=True)
    subprocess.run([sys.executable, ROOT / "src/milestone2.py", "--out", DEVELOPMENT],
                   cwd=ROOT, check=True)


def score_test_year(output: Path) -> None:
    """Evaluate this run's fitted models and count hourly and advance warnings at Shunyi."""
    evaluate_holdout(PANEL, DEVELOPMENT, output)
    choices = read_json(DEVELOPMENT / "freeze.json")["roles"]
    scores = pd.read_csv(output / "test_station_metrics.csv")
    hourly = selected_forecasts(DEVELOPMENT, PANEL)
    verify_station_scores(hourly, scores, choices)
    hourly.to_csv(output / "selected_forecasts.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    episodes, counts = shunyi_episodes(hourly)
    episodes.to_csv(output / "shunyi_episodes.csv", index=False)
    counts.to_csv(output / "shunyi_paired_counts.csv", index=False)

def main() -> None:
    prepare_and_fit()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as temp, threadpool_limits(limits=1, user_api="blas"):
        work = Path(temp)
        print("Scoring the held-out year and estimating uncertainty...", flush=True)
        score_test_year(work)
        
        for path in sorted(work.iterdir()):
            if path.is_file():
                path.replace(RESULTS / path.name)

    scores = pd.read_csv(RESULTS / "test_baselines.csv")
    annual = scores.loc[scores.period == "annual", ["method", "mean_mae", "min_recall", "max_fpr"]]
    print("\nHeld-out year, March 2016 through February 2017")
    print(annual.to_string(index=False, header=["Method", "Mean MAE", "Min recall", "Max FPR"],
                           formatters={"mean_mae": "{:.2f}".format,
                                       "min_recall": "{:.2%}".format, "max_fpr": "{:.2%}".format}))
    print(f"\nResults: {RESULTS}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
