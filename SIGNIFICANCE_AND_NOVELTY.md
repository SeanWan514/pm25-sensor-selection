# Statement of significance and novelty

**Choosing Three Beijing Stations for Six-Hour PM₂.₅ Warnings**

Sean Wan and Christine Herbst · STATS 402 Interdisciplinary Data Analysis

## Significance

An air-quality monitoring team with limited access to live readings faces a decision about which stations to keep online. A network can forecast ordinary concentrations accurately on average while repeatedly missing high-pollution hours at one site. For a team that uses forecasts to decide where to verify conditions, those misses matter. We study this problem using four years of hourly PM₂.₅ measurements from 12 Beijing stations. In our simulation, every target station has historical data for calibration, and each candidate network provides only three live feeds for six-hour forecasts at all 12 sites. [Dataset](https://doi.org/10.24432/C5RK5G)

## Novelty

Hsieh, Lin and Zheng used uncertainty in air-quality inference to recommend locations for new monitoring stations. Alvarado-Alcon and colleagues evaluated forecasting at geographically held-out stations. We study which *existing* feeds to retain after historical calibration. We evaluated all 220 three-station networks using the same ridge forecasting procedure. The accuracy rule minimized average forecast error. The reliability rule maximized recall at the station with the lowest recall, allowing at most 5% higher mean absolute error (MAE). Both rules imposed a 10% annual false-positive cap at each station during selection. Separating fitting, calibration, selection and testing by year let us evaluate the two frozen choices on a subsequent year. [Hsieh et al. (2015)](https://www.microsoft.com/en-us/research/publication/inferring-air-quality-for-station-location-recommendation-based-on-urban-big-data/) · [Alvarado-Alcon et al. (2026)](https://doi.org/10.3390/jsan15040052)

## Evidence

In the 2016–17 test year, replacing Dingling with Shunyi raised minimum station recall from 81.30% to 84.63%. The gain was 3.32 percentage points using unrounded results, with a 2.55% increase in mean MAE. The paired 95% bootstrap interval for the recall gain reached zero. Changping's false-positive rate reached 10.04% under the reliability choice, so the accuracy choice remained preferable between the two under a binding annual cap. [Held-out results](Project/runs/final_test/test_baselines.csv) · [Paired intervals](Project/runs/final_test/paired_intervals.csv)

A retrospective check at Shunyi matched both networks to 597 false alarms. The reliability network warned in advance for 51 confirmed episodes, compared with 46 for the accuracy network. A geographic follow-up on the same test year showed another trade-off. Four equally ranked triples had a maximum nearest-feed distance of 22.47 km, yet their minimum recalls ranged from 76.04% to 81.72%. Together, these results show why monitoring decisions benefit from tracking warnings and false alarms at individual sites alongside geographic coverage and average forecast accuracy. [Matched warnings](Project/runs/ms3_robustness/shunyi_warnings.csv) · [Geographic comparison](Project/runs/geographic_benchmark/test_network_metrics.csv)

**Generative AI acknowledgment.** OpenAI Codex assisted with drafting this statement, packaging the geographic comparison and verifying the reported results.
