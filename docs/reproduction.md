# Experiment and output guide

The [root README](../README.md#quick-start) gives the setup and commands. Run the commands from the repository root. The included UCI archive is the only raw time-series input required, and the geographic comparison uses the included coordinates.

## Primary experiment

Each three-station network supplies live PM₂.₅ measurements at lags of 0, 1, 3, 6, 12 and 24 hours. The models use 18 measurements, 18 missingness indicators and four cyclic calendar features. A separate target-specific ridge model forecasts PM₂.₅ six clock hours ahead at each of the 12 sites. The fitting-year validation chose a common ridge penalty of 100 across the triples.

The year boundaries are defined in [config.json](../config.json). Each interval starts on March 1 and excludes the following March 1.

| Interval | Role |
| --- | --- |
| 2013–14 | Tune and fit the ridge models. Define an observed high hour using the station's fitting-year 90th percentile. |
| 2014–15 | Calibrate each network and target using the 90th percentile of forecasts for observed non-event hours. |
| 2015–16 | Compare all 220 triples and freeze the choices. The accuracy rule minimizes equal-station mean MAE. Both rules require annual FPR at most 10% at every target, and the reliability rule maximizes minimum recall within 5% of the accuracy choice's MAE. |
| 2016–17 | Evaluate the frozen choices and baselines on the same 102,681 observed station-hours. |

[design.json](../design.json) records the expanding-window validation folds, ridge grid and bootstrap settings. Missing outcomes are excluded from scoring. Each site's MAE receives equal weight in the reported mean. Minimum recall and maximum false-positive rate (FPR) identify the weakest station by each measure. CSV rates use fractions, and a blank rate indicates a zero denominator.

## Entry points and outputs

| Command | What it produces |
| --- | --- |
| `python src/verify_submission.py` | Rebuilds the experiment in a temporary directory and compares 26 regenerated files with the published results. |
| `python src/milestone3.py` | Calls [milestone1.py](../src/milestone1.py) for preprocessing and [milestone2.py](../src/milestone2.py) for fitting, calibration and selection. Scores the frozen networks and baselines with [evaluate_holdout.py](../src/evaluate_holdout.py) and checks station and episode counts with [holdout_diagnostics.py](../src/holdout_diagnostics.py). |
| `python src/ms3_robustness.py` | Retrospective matched false-alarm counts, the joint seven-day paired bootstrap and seasonal warning calibration. The [robustness guide](../runs/ms3_robustness/README.md) explains each analysis and its output. |
| `python src/geographic_benchmark.py` | Ranks all triples by distance and scores all ties with the same forecasting pipeline. See the output files below. |
| `python src/verify_development.py` | Checks both selected triples against 24 direct network–target refits. |

[experiment.py](../src/experiment.py) defines the shared forecast features, preprocessing and scoring. The [validation log](../outputs/validation_results.json) records the 19 data and preprocessing checks. The [development freeze](../runs/development/freeze.json) records the selected networks, penalty, protocol and model checksum. The [test protocol](../runs/final_test/test_protocol.json) records the test interval and freeze identifier.

| Primary result | File |
| --- | --- |
| Selected networks and three baselines | [test_baselines.csv](../runs/final_test/test_baselines.csv), filter to `period = annual` |
| Metrics by station and season | [test_station_metrics.csv](../runs/final_test/test_station_metrics.csv) |
| Paired intervals for 1-, 7- and 14-day blocks | [paired_intervals.csv](../runs/final_test/paired_intervals.csv) |
| Shunyi episode-level warnings | [shunyi_paired_counts.csv](../runs/final_test/shunyi_paired_counts.csv) and [shunyi_episodes.csv](../runs/final_test/shunyi_episodes.csv) |
| Hourly predictions, observations and warnings | [selected_forecasts.csv.gz](../runs/final_test/selected_forecasts.csv.gz) |

The baseline rows cover fitting-year calendar medians, the median across 20 fixed random triples and an all-12-feed ridge model using the common penalty. The unconstrained accuracy row coincides with the accuracy choice.

## Geographic comparison

[station_coordinates.csv](../data/metadata/station_coordinates.csv) transcribes longitude and latitude for the same 12 sites from [Tsokov, Lazarova and Aleksieva-Petrova, Table 1](https://doi.org/10.3390/su14095104). The values agree with [Foreback et al., Supplement Table S1](https://acp.copernicus.org/articles/22/11089/2022/acp-22-11089-2022-supplement.pdf).

For each of the 220 triples, [geographic_benchmark.py](../src/geographic_benchmark.py) computes each target's great-circle distance to its nearest live site. It minimizes the maximum distance and then the mean distance across targets. Comparison keys are rounded to nine decimal places in kilometers to resolve floating-point roundoff. All four ties score 22.47 km on the maximum-distance measure and are included in the follow-up. The coordinate rule determines the four candidates before fitting, calibration and scoring. Each candidate uses the primary model procedure and the same observed outcomes in the historical 2016–17 test year.

| Output | Contents |
| --- | --- |
| [candidate_distances.csv](../runs/geographic_benchmark/candidate_distances.csv) | Maximum and mean nearest-feed distances, farthest target and tie membership for all 220 triples |
| [test_network_metrics.csv](../runs/geographic_benchmark/test_network_metrics.csv) | Mean MAE, minimum recall, maximum FPR and relevant sites for all four ties |
| [test_station_metrics.csv](../runs/geographic_benchmark/test_station_metrics.csv) | Station-level event counts, cutoffs, confusion counts and scores |
| [protocol.json](../runs/geographic_benchmark/protocol.json) | Coordinate sources and checksum, development freeze checksum, periods and ranking rule |

Treat the geography results as a follow-up on the same historical test year. Matching false-alarm counts in the robustness supplement also uses test-year labels and serves as a diagnostic. The primary warning cutoffs were calibrated before testing.

## Data

Song Chen, *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository (2017), CC BY 4.0. The [archive](../data/raw/beijing+multi+site+air+quality+data.zip) contains the original hourly measurements. [Dataset and license](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
