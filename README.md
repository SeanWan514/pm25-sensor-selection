# Choosing Three Beijing Stations for Six-Hour PM₂.₅ Warnings

Sean Wan and Christine Herbst · STATS 402 Interdisciplinary Data Analysis · Duke Kunshan University

We compare two ways to choose three live air-quality feeds for six-hour forecasts at 12 Beijing stations. The accuracy rule minimizes mean absolute error. The reliability rule prioritizes the station with the lowest warning recall, subject to limits on error and false positives. Both rules use the same ridge forecast and the same three-feed budget.

Read the [statement of significance and novelty](SIGNIFICANCE_AND_NOVELTY.md) and the [experiment and output guide](Project/README.md).

## Verify the submission

Clone this repository or extract its GitHub ZIP, then open a terminal in the checkout's `Project/` directory. Use Python 3.12. The CPU workflow was verified on macOS arm64 with Python 3.12.7 and the [pinned dependencies](Project/requirements.txt).

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python src/verify_submission.py
```

The verifier copies the source, tests, raw archive, station coordinates and two JSON settings files into a temporary directory. It runs the tests, rebuilds the analyses from those inputs and compares the result tables with the published copies. It compares IDs, timestamps, counts, warning flags and episode lead hours exactly. Floating-point results use absolute tolerance `1e-9` and relative tolerance `1e-10`. A mismatch gives a nonzero exit status and identifies the affected file.

Allow about two minutes on the verification Mac after dependency installation. A successful run ends with this line.

```text
Submission verified: 19 data and pipeline checks passed, 24 direct model refits agreed, 26 published result files matched.
```

## Rebuild individual stages

Run these commands from the same `Project/` directory to regenerate outputs in the checkout. The first rebuilds the hourly panel, fits the candidate networks and scores the frozen models. The next two generate the supplemental results. The last checks the selected networks against direct model refits.

```sh
.venv/bin/python src/milestone3.py
.venv/bin/python src/ms3_robustness.py
.venv/bin/python src/geographic_benchmark.py
.venv/bin/python src/verify_development.py
```

| Location | Contents |
| --- | --- |
| [Project/src](Project/src/) | Preparation, model selection, holdout scoring, follow-up analyses and verification |
| [Project/tests](Project/tests/) | Regression tests for selection boundaries, warning budgets and geographic ties |
| [Project/config.json](Project/config.json) and [Project/design.json](Project/design.json) | Forecast horizon, lag features, year boundaries, selection limits, random seed and bootstrap settings |
| [Project/data/raw](Project/data/raw/) and [Project/data/metadata](Project/data/metadata/) | Bundled UCI station archive and published coordinates |
| [Project/data/processed](Project/data/processed/), [Project/outputs](Project/outputs/) and [Project/runs](Project/runs/) | Generated panels, data checks, models and result tables |
| [Project/history](Project/history/) | Proposal and earlier milestone reports |

## Main result

On the March 2016–February 2017 test year, the reliability network raised minimum station recall from 81.30% to 84.63%, a gain of 3.32 percentage points using the unrounded values. Mean absolute error rose 2.55% and maximum station false-positive rate reached 10.04%. The 95% paired interval for the recall gain reaches zero. Between the two selected networks, the accuracy network met the 10% annual cap at every station.

See the [annual and seasonal baseline comparisons](Project/runs/final_test/test_baselines.csv), [station-level results](Project/runs/final_test/test_station_metrics.csv), [uncertainty and calibration checks](Project/runs/ms3_robustness/) and [geographic comparison](Project/runs/geographic_benchmark/test_network_metrics.csv).

## Data and limitations

The [UCI Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) has 420,768 station-hour records from March 2013 through February 2017. Song Chen provided the dataset under CC BY 4.0. The primary models use PM₂.₅ in µg/m³ and calendar features. The geographic comparison uses the [coordinate sources](Project/README.md#geographic-comparison) listed in the output guide.

The forecasts use historical calibration at all 12 target stations. The held-out year represents one historical period in one city. The high-hour definition measures extremes relative to each station's fitting-year observations. Operational or health decisions require independent validation and thresholds appropriate to the intended use. The annual false-positive constraint applies during network selection. Rates can differ in a later year and across seasons.

## Contributions and assistance

Christine Herbst implemented the original pipeline. Sean Wan coordinated analysis review and submission preparation. OpenAI Codex assisted with the supplemental analyses and their verification, the release documentation and verification tooling, and drafting the significance and novelty statement. The [Milestone 3 source](Project/report/milestone3.tex) documents earlier assistance.
