# Milestone 3 robustness checks

Run from the repository root with the [project environment](../../README.md#quick-start). The supplement uses the archived hourly panel, development freeze, and original held-out forecasts.

```bash
.venv/bin/python src/ms3_robustness.py
```

The script regenerates the selected test forecasts from the saved models, compares them with the archived forecasts, checks the original station scores, and reproduces the original seven-day intervals for the paired differences. The supplement uses the same March 2016–February 2017 test year. Appendix A–C of the [MS3 report (PDF)](../../docs/history/04_Milestone3_Report.pdf) give methods and results.

## False-alarm matching

For each site, let `k` be the original accuracy network’s false alarms among observed test-year non-events. Threshold the reliability scores strictly above their `(k + 1)`th highest non-event score. This gives at most `k` false alarms when scores tie at the boundary. All 12 budgets match exactly in this dataset. Test labels set these retrospective thresholds.

At equal budgets, both networks issue 7,362 false alarms. Their lowest recalls are 81.30% and 83.38%, both at Shunyi. Shunyi detections are 587 and 602 out of 722 high hours. Across all stations, the networks detect 7,798 and 7,795 high station-hours, respectively.

## Joint decision under paired resampling

We replay the original 1,000 season-stratified seven-day paired block draws. Each draw recomputes station extrema. Reliability satisfies all three criteria in 414 draws. The most restrictive criterion is the maximum station false-positive rate of 10%, which it meets in 426 draws. These are resampling frequencies conditional on the frozen comparison.

## Seasonal calibration

Within each station, network, and season, we estimate the 90th percentile of forecast scores on observed calibration-year non-events. We shrink toward the annual cutoff with weights proportional to the seasonal sample size and the chosen number of prior hours. The candidates are 0, 168, and 720 prior hours, plus the annual cutoff. One policy is chosen for both networks on the selection year by minimizing the worst winter FPR excess above 10%. Ties favor greater weakest winter recall, then stronger pooling. The selection year favors zero prior hours.

In the held-out winter, maximum FPR falls from 15.30% to 11.79% for accuracy and from 17.37% to 14.58% for reliability. Minimum winter recall falls from 85.44% to 80.09% and from 86.37% to 80.56%, respectively. The seasonal analysis is a follow-up on the historical test year.

## Output files

| File | Contents |
| --- | --- |
| [matched_false_alarms.csv](matched_false_alarms.csv) | Event and non-event counts, shared budgets and realized false alarms, detections, recalls, and reliability cutoffs for all 12 sites |
| [joint_bootstrap_summary.csv](joint_bootstrap_summary.csv) and [joint_bootstrap_draws.csv](joint_bootstrap_draws.csv) | Counts by criterion and annual metrics and decisions in each valid draw |
| [changping_intervals.csv](changping_intervals.csv) | Observed annual FPR and 95% percentile intervals at Changping |
| [seasonal_selection.csv](seasonal_selection.csv) and [seasonal_cutoffs.csv](seasonal_cutoffs.csv) | Selection-year scores for each pooling policy and the chosen cutoffs |
| [seasonal_test_metrics.csv](seasonal_test_metrics.csv) and [seasonal_station_scores.csv](seasonal_station_scores.csv) | Annual and seasonal test results for both networks under annual and seasonal cutoffs |
| [shunyi_warnings.csv](shunyi_warnings.csv) and [shunyi_episode_leads.csv](shunyi_episode_leads.csv) | Paired warning counts and the longest advance lead per confirmed Shunyi episode |
| [protocol.json](protocol.json) | Frozen-model and forecast digests, bootstrap settings, and seasonal selection rule |

CSV rates are fractions. Lead times are in hours, and blank leads indicate episodes with no advance warning.
