# Stage 4.21B: paired v2 vs v3.1 comparison

## Experimental record

- Completed dispatches: 360/360.
- Physical validations passed: 360/360.
- Terminal target successes: v2 146/180; v3.1 180/180.
- Cost-eligible paired comparisons: 146/180.
- Design: 20 Stage 4.18 scenarios × three forecast conditions × three minimum-SOC policies × two controllers.
- Both controllers received the same actual data, forecasts, tariffs, system parameters, initial SOC, and terminal target within each paired case.
- v3.1 used the pilot-fixed historical residual configuration: window 24, quantile 0.10, minimum 6 samples. Residuals use only information available through the current decision interval.
- Controller dispatch is deterministic. The Stage 4.18 generator seed (`41800 + scenario_id × 1009`) is recorded and verified by reproducing all 60 forecast files from the existing generator; inherited seed columns are labeled separately in the registry.
- Calibration was available for 13 of 168 intervals per v3.1 run (7.74%); it was used only when the terminal was within its configured horizon.
- Metric definitions: PV utilization counts PV delivered to load, charged into the battery, or exported; PV self-consumption excludes exports. Grid-to-load share is direct grid supply divided by load demand. Total grid imports also include any grid charging.

## Descriptive paired outcomes

forecast_condition  minimum_soc_pct  cost_eligible_pairs  eligible_cost_delta_mean  eligible_cost_delta_median  eligible_cost_delta_std
          moderate               20                   10                  -0.02393                    -0.02252                  0.01139
          moderate               30                   14                  -0.00553                    -0.00468                  0.00267
          moderate               40                   20                  -0.00103                     0.00000                  0.00202
           perfect               20                   20                  -0.00000                     0.00000                  0.00000
           perfect               30                   20                   0.00000                     0.00000                  0.00000
           perfect               40                   20                   0.00000                     0.00000                  0.00000
            severe               20                    9                  -0.05093                    -0.04816                  0.03136
            severe               30                   13                  -0.01368                    -0.01204                  0.01126
            severe               40                   20                  -0.00442                    -0.00250                  0.00550

Eligible cost deltas include a case only when both controllers passed physical validation and met the same 50% terminal SOC target within 0.01 percentage points. Raw cost outcomes for other pairs remain available in `run_summary.csv`, but are not treated as like-for-like.

## Controller outcome

- v3.1 met the terminal target in 180/180 cases; v2 met it in 146/180. There were 34 cases improved by v3.1 and 0 cases regressed.
- Among 146 eligible cost pairs, v3.1 was cheaper in 66, equal within numerical tolerance in 80, and more expensive in 0. Mean eligible delta was $-0.00727 per seven-day case.
- Mean throughput was 77.6894 kWh/run for v2 and 77.7105 kWh/run for v3.1. Mean runtime was 0.2121 and 0.2220 seconds/run, respectively.

## Factor-cell summaries

controller forecast_condition  minimum_soc_pct  scenario_count  physical_validation_pass_rate  terminal_soc_success_rate  realized_operating_cost_mean  grid_import_kwh_mean  grid_to_load_share_pct_mean  pv_utilization_pct_mean  pv_self_consumption_pct_mean  pv_curtailment_pct_mean  battery_throughput_kwh_mean  minimum_observed_soc_pct_mean  maximum_soc_pct_mean  soc_std_pct_mean  soc_range_pp_mean  terminal_soc_deviation_pp_mean  runtime_seconds_mean
        v2           moderate          20.0000              20                         1.0000                     0.5000                       45.5319              307.5018                      44.3508                 100.0000                       74.0364                   0.0000                     109.9106                        20.0000               80.0000           20.0677            60.0000                          0.2679                0.2182
        v2           moderate          30.0000              20                         1.0000                     0.7000                       44.9162              310.0679                      46.8492                 100.0000                       72.9252                   0.0000                      79.3655                        30.0000               70.0000           14.8492            40.0000                          0.0865                0.2150
        v2           moderate          40.0000              20                         1.0000                     1.0000                       44.2052              310.0039                      49.7962                 100.0000                       72.4411                   0.0000                      43.3536                        40.0000               60.0000            8.1276            20.0000                          0.0000                0.2083
        v2            perfect          20.0000              20                         1.0000                     1.0000                       45.7714              313.1089                      44.3912                 100.0000                       72.5071                   0.0000                     109.3461                        20.0000               80.0000           19.9622            60.0000                          0.0000                0.2095
        v2            perfect          30.0000              20                         1.0000                     1.0000                       45.0110              312.9185                      46.9055                 100.0000                       72.1422                   0.0000                      78.6545                        30.0000               70.0000           14.8272            40.0000                          0.0000                0.2045
        v2            perfect          40.0000              20                         1.0000                     1.0000                       44.2447              311.2075                      49.8459                 100.0000                       72.1071                   0.0000                      42.7476                        40.0000               60.0000            8.0921            20.0000                          0.0000                0.2141
        v2             severe          20.0000              20                         1.0000                     0.4500                       45.0217              296.5144                      44.2542                 100.0000                       76.9690                   0.0000                     111.1446                        20.0000               80.0000           20.5129            60.0000                          0.4961                0.2123
        v2             severe          30.0000              20                         1.0000                     0.6500                       44.5193              301.8573                      46.7532                 100.0000                       75.1156                   0.0000                      80.5522                        30.0000               70.0000           15.1485            40.0000                          0.1520                0.2131
        v2             severe          40.0000              20                         1.0000                     1.0000                       44.0141              306.3916                      49.7323                 100.0000                       73.4064                   0.0000                      44.1297                        40.0000               60.0000            8.2627            20.0000                          0.0000                0.2135
      v3_1           moderate          20.0000              20                         1.0000                     1.0000                       45.5028              307.4509                      44.3420                 100.0000                       74.0364                   0.0000                     109.9616                        20.0000               80.0000           20.0664            60.0000                          0.0000                0.2255
      v3_1           moderate          30.0000              20                         1.0000                     1.0000                       44.9086              310.0515                      46.8463                 100.0000                       72.9252                   0.0000                      79.3819                        30.0000               70.0000           14.8495            40.0000                          0.0000                0.2251
      v3_1           moderate          40.0000              20                         1.0000                     1.0000                       44.2042              310.0039                      49.7962                 100.0000                       72.4411                   0.0000                      43.3536                        40.0000               60.0000            8.1267            20.0000                          0.0000                0.2193
      v3_1            perfect          20.0000              20                         1.0000                     1.0000                       45.7714              313.1089                      44.3912                 100.0000                       72.5071                   0.0000                     109.3461                        20.0000               80.0000           19.9622            60.0000                          0.0000                0.2160
      v3_1            perfect          30.0000              20                         1.0000                     1.0000                       45.0110              312.9185                      46.9055                 100.0000                       72.1422                   0.0000                      78.6545                        30.0000               70.0000           14.8272            40.0000                          0.0000                0.2229
      v3_1            perfect          40.0000              20                         1.0000                     1.0000                       44.2447              311.2075                      49.8459                 100.0000                       72.1071                   0.0000                      42.7476                        40.0000               60.0000            8.0921            20.0000                          0.0000                0.2221
      v3_1             severe          20.0000              20                         1.0000                     1.0000                       44.9644              296.4202                      44.2379                 100.0000                       76.9690                   0.0000                     111.2388                        20.0000               80.0000           20.5095            60.0000                          0.0000                0.2177
      v3_1             severe          30.0000              20                         1.0000                     1.0000                       44.5021              301.8285                      46.7482                 100.0000                       75.1156                   0.0000                      80.5810                        30.0000               70.0000           15.1475            40.0000                          0.0000                0.2285
      v3_1             severe          40.0000              20                         1.0000                     1.0000                       44.0096              306.3916                      49.7323                 100.0000                       73.4064                   0.0000                      44.1297                        40.0000               60.0000            8.2595            20.0000                          0.0000                0.2208

## Forecast error

                    net_load_forecast_mae_kw  pv_kw_forecast_mae_kw  load_kw_forecast_mae_kw  buy_price_forecast_mae  sell_price_forecast_mae
forecast_condition                                                                                                                           
moderate                             0.21535                0.16153                  0.11110                 0.01282                  0.00531
perfect                              0.00000                0.00000                  0.00000                 0.00000                  0.00000
severe                               0.38290                0.28665                  0.19442                 0.01924                  0.00796

## Pilot-scenario sensitivity

Scenario 01 was the Stage 4.21A.1 controller-selection pilot. Its outcome is reported in `scenario_robustness.csv`; factor summaries also provide an `excluding_pilot_scenario_01` scope. The 19 remaining scenarios are still controlled synthetic variations, not an independent observed test set.

 scenario_id controller  terminal_targets_met  case_count
           1         v2                     7           9
           1       v3_1                     9           9

            terminal_targets_met  case_count
controller                                  
v2                           139         171
v3_1                         171         171

## Interpretation limits

- Scenarios 1–20 are controlled synthetic variations of a base profile. They are not 20 independent observed datasets; summaries and quantiles are descriptive, with no significance claim.
- The experiment covers one synthetic seven-day profile family and the repository's configured battery/grid assumptions. It does not establish real-world performance or external validity.
- The pilot scenario informed controller selection and is therefore also shown separately from the other 19 scenarios.
- Battery throughput is a cycling proxy, not a direct battery degradation or lifetime estimate.
- Cost comparisons across different reserve policies are not pooled; each factor cell has the same reserve policy and terminal target for its controller pair.
- A controller may meet a terminal target while failing other objectives; review physical validation and all metrics alongside cost.
