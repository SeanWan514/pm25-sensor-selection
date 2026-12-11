<h1 align="center">🌫️ Sensor Selection for Sparse PM₂.₅ Monitoring</h1>

<p align="center">
  <strong>Balancing forecast accuracy and warning reliability across Beijing</strong><br>
  Sean Wan and Christine Herbst · STATS 402 Interdisciplinary Data Analysis · Duke Kunshan University
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-2563eb">
  <img alt="CPU workflow" src="https://img.shields.io/badge/compute-CPU-0f766e">
  <img alt="220 candidate networks" src="https://img.shields.io/badge/candidate%20networks-220-7c3aed">
  <img alt="Six-hour forecast horizon" src="https://img.shields.io/badge/forecast-6%20hours-b45309">
  <img alt="26 verified result files" src="https://img.shields.io/badge/reproduction-26%20result%20files-15803d">
</p>

[![Side-by-side satellite maps of Beijing highlight Dingling in the accuracy network and Shunyi in the reliability network. Dongsi and Gucheng are live in both.](docs/figures/beijing-network-comparison.png)](docs/figures/beijing-network-comparison.png)

🗺️ **One station changes.** Both networks keep **Dongsi** and **Gucheng** live. The accuracy rule adds **Dingling** and the reliability rule adds **Shunyi**. All 12 stations remain forecast targets.

<details>
<summary>🗺️ Regional overview and central Beijing close-up</summary>

The first panel shows where all 12 stations sit across the wider area. Its street-map inset labels the eight stations clustered in central Beijing.

[![Regional satellite view of all Beijing monitoring stations with a closer street-map view of the eight central stations.](docs/figures/beijing-station-networks.png)](docs/figures/beijing-station-networks.png)

</details>

🚀 [Quick start](#quick-start) · 📊 [Results](#held-out-results) · 🔬 [Study design](#study-design) · 📁 [Repository map](#repository-map) · 🧾 [Reproduction guide](docs/reproduction.md) · ✍️ [Significance and novelty](SIGNIFICANCE_AND_NOVELTY.md)

## The monitoring problem

**If only three monitors can send live readings, which three should Beijing use to forecast PM₂.₅ six hours ahead at 12 historically monitored sites?** A network can have low average forecast error and still miss many high-pollution hours at one location. We evaluate all 220 three-station combinations with the same ridge modeling procedure and compare two ways to choose a network.

| Selection goal | Development rule |
| --- | --- |
| 🎯 **Accuracy** | Minimize mean absolute error across the 12 targets, subject to an annual false-positive rate of at most 10% at every site. |
| 🛡️ **Reliability** | Maximize the lowest site recall under the same false-positive constraint and within a 5% mean-error allowance relative to the accuracy network. |

## Quick start

Clone this repository or extract its GitHub ZIP and open a terminal in the **repository root**, where `requirements.txt` sits. The CPU workflow was verified on macOS arm64 with Python 3.12.7. The UCI data archive and station coordinates are bundled.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python src/verify_submission.py
```

✅ Allow about two minutes on the verification Mac after dependency installation. The verifier copies the source, tests, and inputs into a temporary directory, rebuilds the study from the original measurements, and compares the regenerated results with the published files. A successful run ends with the following line.

```text
Submission verified: 19 data and pipeline checks passed, 24 direct model refits agreed, 26 published result files matched.
```

The verifier checks IDs, timestamps, counts, warning flags, and episode lead times exactly. Floating-point results use absolute tolerance `1e-9` and relative tolerance `1e-10`. A missing input or mismatch returns a nonzero exit status and names the affected file. For individual stages, see the [reproduction guide](docs/reproduction.md#entry-points-and-outputs).

## Held-out results

The frozen networks were evaluated on the same **102,681 observed station-hours** from March 2016 through February 2017. MAE is the mean of the 12 station-level mean absolute errors. Minimum recall and maximum false-positive rate (FPR) report the weakest station for each metric.

| Network or baseline | Mean MAE (µg/m³) ↓ | Minimum recall ↑ | Maximum FPR ↓ |
| --- | ---: | ---: | ---: |
| 🎯 Accuracy | **32.54** | 81.30% | 9.17% |
| 🛡️ Reliability | 33.37 | **84.63%** | 10.04% |
| All 12 live feeds | 32.98 | 79.09% | 8.92% |
| Median of 20 fixed random triples | 33.95 | 80.85% | 9.63% |
| Calendar climatology | 59.56 | 10.23% | 10.39% |

![Held-out annual comparison showing minimum warning recall, maximum false-positive rate, and mean absolute error for both selected networks.](docs/figures/annual-warning-tradeoff.png)

The reliability network improved minimum recall by **3.32 percentage points** using unrounded scores, with **2.55% higher mean MAE**. The paired seven-day block-bootstrap 95% interval for the recall gain was **0.00 to 5.30 points**. Changping reached **10.04% FPR** with the reliability network. If the annual 10% cap is binding, the accuracy network is the choice between the two. [Baseline scores](runs/final_test/test_baselines.csv) · [Station scores](runs/final_test/test_station_metrics.csv) · [Paired intervals](runs/final_test/paired_intervals.csv)

![Seasonal chart comparing the maximum station false-positive rate of both networks against the 10% annual benchmark.](docs/figures/seasonal-false-positive-rates.png)

- ❄️ **Seasonal failure mode.** Maximum station FPR reached **15.30%** for accuracy and **17.37%** for reliability in winter under the frozen annual cutoffs. [Seasonal scores](runs/final_test/test_network_metrics.csv)
- ⏱️ **Advance warnings at equal false alarms.** At Shunyi, after retrospectively matching both networks to **597 false alarms**, reliability warned in advance for **51** confirmed episodes and accuracy for **46**. Test-year labels set those matched cutoffs. [Warning counts](runs/ms3_robustness/shunyi_warnings.csv)
- 📍 **Geographic coverage.** Four networks tied under the coordinate-only coverage rule. Each put every target within **22.47 km** of a live feed, yet minimum recall ranged from **76.04% to 81.72%**. [Geographic scores](runs/geographic_benchmark/test_network_metrics.csv)

## Study design

The UCI Beijing Multi-Site Air Quality dataset records hourly observations at 12 sites from March 2013 through February 2017, with 420,768 station-hour records. The forecast uses 18 PM₂.₅ readings from three live feeds, 18 missingness indicators, and four calendar features. Each target has a separate ridge model. A high-pollution hour exceeds that target's fitting-year 90th percentile. This is a station-relative research threshold. [UCI dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

| Period | What the data determine |
| --- | --- |
| 2013–14 | Fit preprocessing and ridge models. Use expanding-window validation to choose a shared ridge penalty of 100. |
| 2014–15 | Calibrate station-specific warning cutoffs using observed non-events. |
| 2015–16 | Compare all 220 triples and freeze the two selected networks and their cutoffs. |
| 2016–17 | Evaluate the frozen choices, compare baselines, and estimate paired uncertainty. |

📌 **Interpretation.** This study covers one city, one held-out year, and sites with historical measurements available for fitting. The 10% constraint applies during selection and later annual or seasonal rates can differ. Operational use would require validation on another period and thresholds appropriate to its warning policy. [Experiment and output guide](docs/reproduction.md)

## Repository map

```text
src/          Data preparation, fitting, holdout scoring, and verification
tests/        Regression tests for constraints and ties
data/         Bundled raw inputs, station coordinates, and generated hourly panels
outputs/      Data quality checks, exploratory plots, and preprocessing artifacts
runs/         Frozen development results, held-out scores, and follow-up analyses
docs/         Experiment guide, milestone documents, and README figures
```

The root [config.json](config.json) and [design.json](design.json) specify the time blocks, features, selection limits, and bootstrap settings. [requirements.txt](requirements.txt) pins the Python dependencies. Code entry points run from the repository root.

## Data, credits, and contributions

- **Data.** Song Chen, *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository, CC BY 4.0. [Dataset and license](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- **Map.** Station coordinates follow the sources documented in the reproduction guide. Satellite imagery is Sentinel-2 cloudless by EOX IT Services GmbH and contains modified Copernicus Sentinel data from 2016 and 2017. It was cropped and recolored. Street data © OpenStreetMap contributors, with rendering by EOX and MapServer. The full map includes source credits for the airport and station positions. [Coordinate sources](docs/reproduction.md#geographic-comparison) · [EOX attribution and license](https://cloudless.eox.at/documentation/license) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)
- **Team.** Christine Herbst implemented the original pipeline. Sean Wan coordinated analysis review and submission preparation. OpenAI Codex assisted with supplemental analyses and verification, documentation and verification tooling, README figures, and drafting the significance and novelty statement. [Milestone 3 report (PDF)](docs/history/04_Milestone3_Report.pdf)
