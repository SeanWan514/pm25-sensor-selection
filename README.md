# Choosing Three Beijing Stations for Six-Hour PM₂.₅ Warnings

Sean Wan and Christine Herbst · STATS 402 Interdisciplinary Data Analysis · Duke Kunshan University

We compare two ways to choose three live air-quality feeds for six-hour forecasts at 12 Beijing stations. The accuracy rule minimizes mean absolute error. The reliability rule prioritizes the station with the lowest warning recall, subject to limits on error and false positives. Both rules use the same ridge forecast and the same three-feed budget.

Read the [statement of significance and novelty](SIGNIFICANCE_AND_NOVELTY.md) and the [experiment and output guide](Project/README.md).

## Run the analysis

Use Python 3.12. The release was verified on macOS arm64 with Python 3.12.7 and the [pinned dependencies](Project/requirements.txt). The analysis runs on a CPU. The original station archive is included.

```sh
git clone https://github.com/SeanWan514/pm25-sensor-selection.git
cd pm25-sensor-selection/Project
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/milestone3.py
.venv/bin/python src/ms3_robustness.py
.venv/bin/python src/geographic_benchmark.py
.venv/bin/python src/verify_development.py
```

If you already have the repository or download it as a ZIP, start in its `Project/` folder. The first analysis command rebuilds the hourly panel from the raw archive, runs the data checks, selects networks and scores the frozen models. The next two commands write the supplemental results. The last command checks the two selected networks against 24 direct network–target refits. On the verification Mac, the four commands took about two minutes after dependency installation.

| Location | Contents |
| --- | --- |
| [Project/src](Project/src/) | Preparation, model selection, holdout scoring and follow-up scripts |
| [Project/config.json](Project/config.json) and [Project/design.json](Project/design.json) | Forecast horizon, lag features, year boundaries, selection limits, random seed and bootstrap settings |
| [Project/data](Project/data/) | Original UCI station archive, derived hourly panels and published station coordinates |
| [Project/runs](Project/runs/) | Development scores, frozen models, held-out forecasts and supplemental tables |
| [Project/history](Project/history/) | Proposal and earlier milestone reports |

## Main result

On the March 2016–February 2017 test year, the reliability network raised minimum station recall from 81.30% to 84.63%, a gain of 3.32 percentage points using the unrounded values. Mean absolute error rose 2.55% and maximum station false-positive rate reached 10.04%. The 95% paired interval for the recall gain reaches zero. Between the two selected networks, the accuracy network met the 10% annual cap at every station.

See the [annual results](Project/runs/final_test/test_baselines.csv), [uncertainty and calibration checks](Project/runs/ms3_robustness/) and [geographic comparison](Project/runs/geographic_benchmark/).

## Data and limitations

The [UCI Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) has 420,768 station-hour records from March 2013 through February 2017. Song Chen provided the dataset under CC BY 4.0. The primary models use PM₂.₅ in µg/m³ and calendar features. The geographic comparison uses the [coordinate sources](Project/README.md#geographic-comparison) listed in the output guide.

The forecasts use historical calibration at all 12 target stations. The held-out year represents one historical period in one city. The high-hour definition measures extremes relative to each station's fitting-year observations. Operational or health decisions require independent validation and thresholds appropriate to the intended use. The annual false-positive constraint applies during network selection. Rates can differ in a later year and across seasons.

## Contributions and assistance

Christine Herbst implemented the original pipeline. Sean Wan coordinated analysis review and submission preparation. OpenAI Codex assisted with the supplemental analyses and their verification, the release documentation and drafting the significance and novelty statement. The [Milestone 3 source](Project/report/milestone3.tex) documents earlier assistance.
