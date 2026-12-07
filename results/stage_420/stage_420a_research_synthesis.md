# Stage 4.20A — Consolidated Research Results

## Experiment scope

- 20 controlled synthetic operating scenarios.
- 3 forecast conditions: perfect, moderate, severe.
- 3 minimum-SOC policies: 20%, 30%, 40%.
- 180 MPC experiments.
- Seven-day continuous simulations.
- MPC prediction horizon: 12 hours.
- Initial and final SOC target: 50%.
- Intermediate terminal-energy penalty: 0.25.

All profiles and forecast-error levels are synthetic experimental inputs, not measured Bangladesh data.

## Mean realized operating cost

| Forecast | 20% SOC | 30% SOC | 40% SOC |
|---|---:|---:|---:|
| Perfect | $28.562 | $30.285 | $32.194 |
| Moderate | $28.773 | $30.516 | $32.468 |
| Severe | $29.118 | $30.859 | $32.805 |

## Mean grid import

| Forecast | 20% SOC | 30% SOC | 40% SOC |
|---|---:|---:|---:|
| Perfect | 258.54 | 262.73 | 271.01 |
| Moderate | 272.16 | 274.33 | 277.86 |
| Severe | 275.61 | 277.81 | 281.62 |

## Mean battery throughput

| Forecast | 20% SOC | 30% SOC | 40% SOC |
|---|---:|---:|---:|
| Perfect | 242.61 | 214.91 | 189.56 |
| Moderate | 241.77 | 214.01 | 186.52 |
| Severe | 242.79 | 215.86 | 189.67 |

## Validation

- Validation rows: 180
- Passed: 180
- Failed: 0

## Interpretation

Across the tested synthetic scenarios, higher minimum SOC reserves were associated with higher realized operating costs and lower battery throughput. More severe forecast uncertainty was associated with higher realized operating costs.

The reserve–forecast interaction is less conclusive than the main forecast and reserve effects. It should be interpreted using paired scenario differences and their confidence intervals.

## Limitations

The 20 scenarios are controlled perturbations of a common synthetic profile, not 20 independent measured datasets. The forecast error levels are experimental assumptions. The perfect-forecast condition is a perfect-forecast 12-hour MPC reference, not a global 168-hour perfect-foresight optimum. Battery throughput is not a validated degradation model. The results do not establish field performance in Bangladesh.

## Generated figures

- `figures/figure_420a_operating_cost.png`
- `figures/figure_420a_grid_and_throughput.png`
- `figures/figure_420a_reserve_forecast_interaction.png`