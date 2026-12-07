# Stage 4.21A.1 comparative pilot

## Experimental record

- Nine paired cases: scenario 01 × three forecast conditions × three SOC reserve policies.
- Controllers: original forecast-aware rule-based EMS v2, upper-corridor v3, and historical-error-aware v3.1.
- All controllers used the same Stage 4.18 scenario inputs, physical parameters, initial SOC, 12-step forecast horizon, and 0.01 percentage-point terminal tolerance.
- v3.1 calibration: 24-interval historical window, 0.10 residual quantile, minimum 6 historical samples.
- Dataset classification: synthetic experimental profile, not an observed dataset.

## Validation

- Completed dispatches: 27/27.
- Physical validations passed: 27/27.
- Terminal SOC targets met: 23/27.
- Eligible pairwise cost comparisons: 21/27.

## Case results

forecast_condition  minimum_soc_pct controller  realized_operating_cost  battery_throughput_kwh  terminal_soc_pct  terminal_soc_deviation_pp  terminal_soc_met  physical_validation_passed  terminal_calibration_available_intervals
           perfect          20.0000         v2                  45.0024                115.6269           50.0000                     0.0000              True                        True                                       NaN
           perfect          20.0000         v3                  45.0024                115.6269           50.0000                     0.0000              True                        True                                       NaN
           perfect          20.0000       v3_1                  45.0024                115.6269           50.0000                     0.0000              True                        True                                   13.0000
           perfect          30.0000         v2                  44.1761                 83.5848           50.0000                     0.0000              True                        True                                       NaN
           perfect          30.0000         v3                  44.1761                 83.5848           50.0000                     0.0000              True                        True                                       NaN
           perfect          30.0000       v3_1                  44.1761                 83.5848           50.0000                     0.0000              True                        True                                   13.0000
           perfect          40.0000         v2                  43.3289                 45.1133           50.0000                     0.0000              True                        True                                       NaN
           perfect          40.0000         v3                  43.3289                 45.1133           50.0000                     0.0000              True                        True                                       NaN
           perfect          40.0000       v3_1                  43.3289                 45.1133           50.0000                     0.0000              True                        True                                   13.0000
          moderate          20.0000         v2                  44.6245                116.1115           50.0816                     0.0816             False                        True                                       NaN
          moderate          20.0000         v3                  44.6245                116.1115           50.0816                     0.0816             False                        True                                       NaN
          moderate          20.0000       v3_1                  44.6058                116.1270           50.0000                     0.0000              True                        True                                   13.0000
          moderate          30.0000         v2                  44.0790                 84.0849           50.0000                     0.0000              True                        True                                       NaN
          moderate          30.0000         v3                  44.0790                 84.0849           50.0000                     0.0000              True                        True                                       NaN
          moderate          30.0000       v3_1                  44.0750                 84.0849           50.0000                     0.0000              True                        True                                   13.0000
          moderate          40.0000         v2                  43.3943                 45.7744           50.0000                     0.0000              True                        True                                       NaN
          moderate          40.0000         v3                  43.3943                 45.7744           50.0000                     0.0000              True                        True                                       NaN
          moderate          40.0000       v3_1                  43.3943                 45.7744           50.0000                     0.0000              True                        True                                   13.0000
            severe          20.0000         v2                  43.7791                116.9505           50.1428                     0.1428             False                        True                                       NaN
            severe          20.0000         v3                  43.7791                116.9505           50.1428                     0.1428             False                        True                                       NaN
            severe          20.0000       v3_1                  43.7446                116.9776           50.0000                     0.0000              True                        True                                   13.0000
            severe          30.0000         v2                  43.2833                 84.9355           50.0000                     0.0000              True                        True                                       NaN
            severe          30.0000         v3                  43.2833                 84.9355           50.0000                     0.0000              True                        True                                       NaN
            severe          30.0000       v3_1                  43.2759                 84.9355           50.0000                     0.0000              True                        True                                   13.0000
            severe          40.0000         v2                  42.8638                 46.8551           50.0000                     0.0000              True                        True                                       NaN
            severe          40.0000         v3                  42.8638                 46.8551           50.0000                     0.0000              True                        True                                       NaN
            severe          40.0000       v3_1                  42.8638                 46.8551           50.0000                     0.0000              True                        True                                   13.0000

## Interpretation limits

- A pair's cost difference is included only when both controllers pass physical validation and meet the terminal SOC target; the other cost values remain descriptive, not like-for-like.
- The v2/v3/v3.1 pilot contains one synthetic scenario. It does not establish statistical significance, generalization, or real-world performance.
- Battery throughput is a cycling proxy, not a direct degradation or lifetime estimate.
- v3.1 calibration availability is reported; its historical-residual mechanism is causal but does not guarantee terminal SOC.
