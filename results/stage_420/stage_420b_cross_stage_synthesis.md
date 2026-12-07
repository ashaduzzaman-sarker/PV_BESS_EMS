# Stage 4.20B — Cross-Stage Research Synthesis

## Experiment structure

- Stage 4.15: one seven-day continuous synthetic MPC case.
- Stage 4.16: three reserve policies on the same seven-day case.
- Stage 4.17: 20 controlled synthetic scenarios and three reserve policies.
- Stage 4.18: 20 scenarios, three forecast conditions, and three reserve policies.
- Stage 4.19: statistical reproducibility audit.

These stages are related experiments and must not be pooled as independent datasets.

## Completeness audit

- Stage 4.15 summary rows: 1
- Stage 4.16 policy rows: 3
- Stage 4.17 runs: 60
- Stage 4.18 runs: 180
- Completeness checks passed: 10/10

## Stage 4.17: Twenty-scenario reserve policy results

| Minimum SOC | Mean cost (USD) | Cost SD | Mean grid import (kWh) | Mean throughput (kWh) |
|---:|---:|---:|---:|---:|
| 20% | 28.8190 | 1.4755 | 271.418 | 243.533 |
| 30% | 30.5691 | 1.5039 | 274.148 | 215.916 |
| 40% | 32.5199 | 1.5076 | 278.153 | 188.426 |

## Stage 4.18: Forecast uncertainty results

| Forecast | Reserve | Mean cost (USD) | Cost SD | Mean grid import (kWh) | Mean throughput (kWh) |
|---|---:|---:|---:|---:|---:|
| moderate | 20% | 28.7729 | 1.4260 | 272.162 | 241.765 |
| moderate | 30% | 30.5155 | 1.4692 | 274.325 | 214.006 |
| moderate | 40% | 32.4681 | 1.4790 | 277.857 | 186.519 |
| perfect | 20% | 28.5617 | 1.3881 | 258.544 | 242.613 |
| perfect | 30% | 30.2846 | 1.4201 | 262.725 | 214.910 |
| perfect | 40% | 32.1945 | 1.4291 | 271.010 | 189.556 |
| severe | 20% | 29.1177 | 1.4832 | 275.615 | 242.793 |
| severe | 30% | 30.8593 | 1.5309 | 277.807 | 215.862 |
| severe | 40% | 32.8048 | 1.5305 | 281.623 | 189.672 |

## Cross-stage reproduction

| Metric | Stage 4.15 | Stage 4.16 (20%) | Stage 4.17 Scenario 1 (20%) | Pass |
|---|---:|---:|---:|---|
| realized_operating_cost | 27.98909191 | 27.98909191 | 27.98909191 | True |
| grid_import_kwh | 266.55418347 | 266.55418347 | 266.55418347 | True |
| grid_export_kwh | 55.62773026 | 55.62773026 | 55.62773026 | True |
| battery_throughput_kwh | 246.76797305 | 246.76797305 | 246.76797305 | True |
| curtailment_kwh | 0.00000000 | 0.00000000 | 0.00000000 | True |

## Interpretation

The multi-scenario results provide a broader synthetic robustness assessment than the initial single-profile experiment. The forecast-condition experiment separately examines how assumed forecast errors affect MPC operating outcomes.

The 20 scenarios are controlled perturbations of a common synthetic profile, not independent measured weather or demand records. Stage 4.15, 4.16, 4.17, and 4.18 therefore represent linked experimental stages, not independent samples that can be pooled to inflate the sample size.

## Important limitations

- Synthetic PV, load, tariff, and forecast error profiles.
- Perfect forecast is a perfect-forecast 12-hour MPC reference, not a global 168-hour perfect-foresight optimum.
- No validated battery degradation or lifetime model.
- Throughput is an operational proxy only.
- No field validation with measured Bangladesh data.
- Reserve sensitivity conclusions are conditional on the tested system, tariffs, and constraints.

## Generated figures

- `figures/figure_420b_stage417_policy_robustness.png`
- `figures/figure_420b_stage418_forecast_effect.png`
- `figures/figure_420b_reproduction_check.png`