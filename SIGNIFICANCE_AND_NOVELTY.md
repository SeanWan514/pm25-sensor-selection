# Statement of Significance and Novelty

**Choosing Three Beijing Stations for Six-Hour PM₂.₅ Warnings**

Sean Wan and Christine Herbst · STATS 402 Interdisciplinary Data Analysis

## Significance

When an air-quality monitoring team can keep only three data feeds live, it must decide which stations to retain for forecasting at every site. Low average error can hide a site where warnings repeatedly miss local pollution peaks. A six-hour warning could help a monitoring team prioritize where to verify a developing episode, while frequent false alarms could divert that effort. We used four years of hourly measurements from 12 Beijing stations to simulate this decision. All 12 target sites had historical measurements, and we defined a high-pollution hour as one above the station’s fitting-year 90th percentile. [Chen, UCI dataset (2017)](https://doi.org/10.24432/C5RK5G)

## Novelty

Hsieh et al. used uncertainty in air-quality inference to recommend where to place new stations. Kelp et al. optimized sensor placement to capture PM₂.₅ extremes and increase monitoring in low-income and nonwhite neighborhoods. Alvarado-Alcon et al. tested whether sparse-network forecasts generalize to stations held out geographically. Our contribution is a controlled comparison of selection rules for **existing live feeds** at historically monitored sites. We evaluated all 220 three-station networks using the same ridge forecasting procedure. Both rules required each station’s annual false-positive rate to stay at or below 10% during selection. The accuracy rule minimized mean absolute error (MAE). The reliability rule maximized the lowest station recall while allowing up to 5% higher MAE. Fitting, warning calibration, network selection, and testing used separate chronological years. [Hsieh et al. (2015)](https://www.microsoft.com/en-us/research/publication/inferring-air-quality-for-station-location-recommendation-based-on-urban-big-data/) · [Kelp et al. (2023)](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023GH000834) · [Alvarado-Alcon et al. (2026)](https://www.mdpi.com/2224-2708/15/4/52)

## Evidence

Across 102,681 observed station-hours in the 2016–17 held-out year, replacing Dingling with Shunyi raised minimum recall from **81.30% to 84.63%**, a gain of **3.32 percentage points** using unrounded scores. Mean MAE increased **2.55%**. The paired seven-day block-bootstrap 95% interval for the recall gain was **0.00 to 5.30 percentage points**. Maximum station false-positive rates were **9.17%** for accuracy and **10.04%** for reliability. Changping’s exceedance makes the accuracy network the choice between the two when the 10% cap is binding. [Held-out results](https://github.com/SeanWan514/pm25-sensor-selection/blob/ff81b60020266393572d8de932356f468193de43/runs/final_test/test_baselines.csv) · [Paired intervals](https://github.com/SeanWan514/pm25-sensor-selection/blob/ff81b60020266393572d8de932356f468193de43/runs/final_test/paired_intervals.csv) · [Station scores](https://github.com/SeanWan514/pm25-sensor-selection/blob/ff81b60020266393572d8de932356f468193de43/runs/final_test/test_station_metrics.csv)

At Shunyi, retrospectively matching both networks to **597 false alarms** using test-year labels yielded advance warnings for **51 of 78** confirmed episodes with reliability and **46 of 78** with accuracy. Four networks tied in the distance-only benchmark. In each, the farthest station was **22.47 km** from its nearest live feed. Their minimum recalls ranged from **76.04% to 81.72%**. In this historical Beijing test, warning coverage therefore warrants direct evaluation alongside average error and geographic coverage. [Matched warnings](https://github.com/SeanWan514/pm25-sensor-selection/blob/ff81b60020266393572d8de932356f468193de43/runs/ms3_robustness/shunyi_warnings.csv) · [Geographic comparison](https://github.com/SeanWan514/pm25-sensor-selection/blob/ff81b60020266393572d8de932356f468193de43/runs/geographic_benchmark/test_network_metrics.csv)

**Generative AI acknowledgment.** OpenAI Codex assisted with drafting and revising this statement, checking the citations and results, and packaging the geographic comparison.
