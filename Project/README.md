# Choosing three Beijing stations for six-hour PM₂.₅ warnings

STATS 402 · Sean Wan and Christine Herbst · Duke Kunshan University

We compare two ways to choose three live Beijing stations for six-hour PM₂.₅ forecasts at twelve sites. One selection rule minimizes mean forecast error. The other prioritizes recall at the least well-served site under limits on error and false positives.

## Reproduce the analysis

From the repository root on macOS, run the following with Python 3.12 installed.

```bash
cd Project
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/milestone3.py
.venv/bin/python src/ms3_robustness.py
```

The first command reads the included UCI station archive, rebuilds the hourly data, tunes ridge regression on the fitting year, selects the networks, and evaluates the frozen choices on March 2016–February 2017. It prints the annual comparison and writes the result CSVs and hourly forecasts to `runs/final_test/`. CSV rates are fractions. The report and terminal display them as percentages.

| Stage | Code | Outputs |
| --- | --- | --- |
| Prepare the hourly observations | [milestone1.py](src/milestone1.py) | [Quality audit](outputs/quality_audit.json) and [validation checks](outputs/validation_results.json) |
| Fit, calibrate, and select across 220 triples | [milestone2.py](src/milestone2.py) | [Development metrics and frozen models](runs/development/) |
| Score the holdout and verify station and episode results | [evaluate_holdout.py](src/evaluate_holdout.py) and [holdout_diagnostics.py](src/holdout_diagnostics.py) | [Final test results](runs/final_test/) |

[config.json](config.json) defines the forecast horizon, lags, annual periods, and warning limits. [design.json](design.json) defines the ridge grid, validation windows, and bootstrap settings. After the full run, `.venv/bin/python src/verify_development.py` checks the two selected triples against 24 direct network–target refits.

## Find the report evidence

| Report | Output |
| --- | --- |
| Table 2, annual baselines | [test_baselines.csv](runs/final_test/test_baselines.csv), filter to `period = annual` |
| Tables 3–4, stations and seasons | [test_station_metrics.csv](runs/final_test/test_station_metrics.csv) |
| Table 5, paired intervals | [paired_intervals.csv](runs/final_test/paired_intervals.csv) |
| Table 6, Shunyi episodes and warnings | [shunyi_paired_counts.csv](runs/final_test/shunyi_paired_counts.csv) and [shunyi_episodes.csv](runs/final_test/shunyi_episodes.csv) |

The [test protocol](runs/final_test/test_protocol.json) records the frozen choices and evaluation period. [selected_forecasts.csv.gz](runs/final_test/selected_forecasts.csv.gz) contains origins, targets, predictions, observations, and warning decisions for the two selected networks.

The second command runs the matched false-alarm, joint bootstrap, and seasonal calibration checks. The [robustness supplement](runs/ms3_robustness/) contains the complete station tables, paired draws, and selected cutoffs behind the report appendices.

## Compile the MS3 report

Open the [report folder](report/) in Overleaf with [milestone3.tex](report/milestone3.tex) as the main document and pdfLaTeX as the compiler. Keep `references.bib` and the `results/` folder beside the main file. This separate build uses the checked table and figure assets from the analysis. [Earlier milestone reports](history/) are available for context.

## Data

Song Chen, *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository (2017), licensed under CC BY 4.0. The original station data are included in `data/raw/`. [Dataset and license](https://doi.org/10.24432/C5RK5G)
