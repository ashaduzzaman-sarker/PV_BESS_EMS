# PV–BESS–grid model, controller contracts, and research environment

**Status:** documents the existing controllers and the initial research environment. Simulation validation is not field validation or a formal safety guarantee.

## Physical quantities and sign convention

The code uses AC-side power in kW, battery stored energy in kWh, and an interval duration `dt` in hours. Charge and discharge powers are represented as nonnegative magnitudes. Charge is positive into the battery; discharge is positive out of it.

The battery transition implemented by the MILP, MPC, and rule controllers is:

\[
E_{t+1}=E_t+\Delta t\left(\eta_c P_{c,t}-\frac{P_{d,t}}{\eta_d}\right)
\]

where \(E_t\) is stored energy, \(P_{c,t}\) and \(P_{d,t}\) are AC-side charge/discharge powers, and \(\eta_c,\eta_d\) are the respective efficiencies. The corresponding state of charge is:

\[
SOC_t=100\frac{E_t}{E_{\max}}
\]

This is the convention encoded in `src/ems_optimizer.py` and `src/mpc_optimizer.py`. The default interval is one hour; generated Stage 4.17/4.18 profiles contain 168 sequential hourly rows.

## Explicit energy-flow model

The optimizer separates these nonnegative AC-side flows:

- \(P_{pv,L}\): PV to local load.
- \(P_{pv,C}\): PV to battery charging.
- \(P_{pv,E}\): PV exported to grid.
- \(P_{curt}\): curtailed PV.
- \(P_{g,L}\): grid to local load.
- \(P_{g,C}\): grid to battery charging.
- \(P_{b,L}\): battery to local load.

For each interval, the implemented allocation constraints are:

\[
P_{pv,L}+P_{pv,C}+P_{pv,E}+P_{curt}=P_{pv}
\]
\[
P_{pv,L}+P_{b,L}+P_{g,L}=P_L
\]
\[
P_c=P_{pv,C}+P_{g,C},\qquad P_d=P_{b,L}
\]
\[
P_{g}^{in}=P_{g,L}+P_{g,C},\qquad P_{g}^{out}=P_{pv,E}
\]

Combining the allocation equations gives the AC-side balance:

\[
P_{pv}+P_g^{in}+P_d=P_L+P_c+P_g^{out}+P_{curt}
\]

PV export is the only modeled export source. There is no battery-to-grid export flow or action.

## Hard operating constraints in the MILP/MPC

The common parameter defaults in `src/ems_optimizer.py` are:

| Parameter | Default |
|---|---:|
| Battery capacity | 20 kWh |
| Initial / terminal SOC | 50% / 50% |
| Minimum / maximum SOC | 20% / 90% |
| Maximum charge / discharge | 5 / 5 kW |
| Charge / discharge efficiency | 0.95 / 0.95 |
| Grid import / export limit | 15 / 10 kW |
| Interval duration | 1 hour |
| Throughput / curtailment objective coefficients | 0.005 / 0.001 |

The MILP constrains \(E_{\min}\le E_t\le E_{\max}\), charge and discharge to their configured limits, and uses binary operating modes so charge/discharge and grid import/export cannot occur simultaneously. `optimize_ems` enforces terminal energy equality at the end of its full input horizon. A solver result that is not `Optimal` raises an error.

The default objective sums interval energy purchase cost minus PV export revenue, plus configured throughput and curtailment terms. The tariff currency/units and objective-coefficient units are not defined by the input data documentation; confirm them before interpreting costs as a particular currency or comparing external datasets.

## MPC behavior

`run_mpc_ems(df, p=None, horizon=6, terminal_penalty=0.05, diagnostic_label=None)` uses current measured PV/load/tariffs for the first interval and forecasts for future intervals, solves a MILP, implements only the first action, updates battery energy, and repeats. In the Stage 4.18 experiment, the configured horizon is 12 and the intermediate terminal penalty is 0.25.

The MPC window is `data.iloc[current_t:current_t+horizon]`: its 12-step Stage 4.18 window includes the current measured interval and 11 subsequent forecast intervals. Intermediate windows apply a soft absolute terminal-energy deviation penalty. When the window reaches the actual end of the input series, terminal energy is a hard equality. Infeasibility writes diagnostics beneath `results/mpc_infeasibility_diagnostics/` before raising.

## Controller interface and information differences

| Controller | Public call / return | Information and terminal behavior |
|---|---|---|
| Full-horizon MILP | `optimize_ems(df, p) -> (dispatch, summary)` | Actual PV/load/tariffs for the whole supplied horizon; hard terminal SOC equality; not a receding-horizon policy |
| MPC | `run_mpc_ems(df, p=None, horizon=6, terminal_penalty=0.05, diagnostic_label=None) -> (dispatch, summary)` | Current actual measurements plus forecast values; receding horizon; hard terminal constraint only when the prediction window reaches the actual final interval |
| Original rule EMS | `run_rule_based_ems(df, p) -> (dispatch, summary)` | Current actual values only; PV-first; no grid charging; terminal SOC is not enforced |
| Terminal-corridor rule EMS | `run_terminal_rule_based_ems(df, p) -> (dispatch, summary)` | Current actual values; narrowing SOC corridor and optional grid charging; no forecast; terminal SOC target is a policy goal, not a hard equality |
| Earlier forecast-aware rule EMS | `run_forecast_aware_ems(df, p) -> (dispatch, summary)` | Current actual values and forecasts; the helper estimates PV-first battery movement through the remaining input series; terminal SOC is a target, not a guarantee |
| Stage 4.21 v2 | `run_forecast_aware_ems_v2(df, p, horizon=12) -> (dispatch, summary)` | Current actual values and forecast values over up to 12 subsequent intervals; lower reachability floor and tariff preference; terminal target is not a hard constraint |
| Stage 4.21 v3 | `run_forecast_aware_ems_v3(df, p, horizon=12) -> (dispatch, summary)` | v2 dispatch structure plus a forecast upper terminal-energy corridor |
| Stage 4.21 v3.1 | `run_forecast_aware_ems_v3_1(df, p, horizon=12) -> (dispatch, summary)` | v3 structure plus rolling historical net-load forecast residual adjustment; residuals are restricted to observations through the current interval |

For the Stage 4.21 rule controllers, the future forecast slice begins at `t+1` and can include 12 future intervals. Thus their “12-hour horizon” is not the same information set as the Stage 4.18 MPC’s 12 rows including the current interval. The paired Stage 4.21 v2/v3.1 experiment uses the same rule-controller convention for both controllers. Any rule-versus-MPC comparison must align the future information set or report the difference explicitly.

The v2/v3 validators do not explicitly reject fractional horizon values, unlike v3.1. Stage 4.21 experiments pass integer 12; preserve those controller baselines and address broader validation through a versioned change or adapter.

The observed fractional-horizon behavior is not equivalent across versions: v2 passes the value through and raises a `TypeError` during forecast iteration; v3 converts it to an integer and truncates it; v3.1 rejects it with `ValueError`. This was confirmed with the same three-row input and `horizon=1.5`. The behavior is outside the recorded integer-horizon experiments.

## Input validation and returned schemas

The original actual-data rule controllers use `ems_optimizer.validate_inputs` and require `hour`, `pv_kw`, `load_kw`, `buy_price`, and `sell_price`. The earlier forecast-aware controller and Stage 4.21 v2/v3/v3.1 additionally require `pv_forecast_kw`, `load_forecast_kw`, `buy_price_forecast`, and `sell_price_forecast`. Stage 4.21 controllers return `(dispatch_dataframe, summary_dict)`, but the returned columns and summary keys are version-specific; the comparison runner and its validator provide the common evaluation layer.

| Implementation | Verified validation behavior and limitations |
|---|---|
| `ems_optimizer.validate_inputs` (used by the original and terminal-corridor rule EMS) | Checks required actual-data columns, empty/missing/non-numeric/non-finite values, nonnegative PV/load/tariffs, SOC bounds, efficiencies, and nonnegative power/grid limits. It does not check hour ordering, uniqueness, or interval regularity. |
| Earlier forecast-aware controller | Checks forecast columns, numeric finite and nonnegative values, unique chronological hours, and selected system parameters. It does not require regularly spaced hours. |
| Stage 4.21 v2 | Checks forecast columns, numeric finite and nonnegative values, unique chronological hours, positive capacity/timestep, SOC bounds, and efficiencies. Power and grid-limit validation is incomplete. |
| Stage 4.21 v3 | Uses the v2 data checks and checks positive capacity, timestep, power limits, and grid limits; those limit checks do not explicitly reject non-finite values. |
| Stage 4.21 v3.1 | Checks DataFrame type, required data columns and parameter keys, numeric finite data, chronological unique hours, integer horizon, finite positive power/capacity/timestep/grid limits, valid SOC/efficiencies, and calibration settings. Calibration defaults are window 24, quantile 0.10, and minimum samples 6. |

Across the forecast-aware implementations, `hour` is treated as an ordered interval label; no validator verifies that timestamps are equally spaced or that the label timezone is meaningful. Forecast and actual tariff inputs are also required to be nonnegative, so negative-price operation is not covered by these interfaces.

The v3.1 helper estimates forecast error from rows no later than the current decision interval. A runtime perturbation check changed actual PV/load after row 5 while holding forecasts and prices fixed; dispatch through row 5 remained identical. A persistent regression test applies this perturbation to forecast-aware v2, v3, and v3.1 and checks that earlier full-controller dispatch is unchanged.

## Initial implemented RL environment

`src/battery_environment.py` provides a deterministic, Gym-style `reset`/`step` environment without adding Gymnasium or another dependency. `BatterySystemConfig` defaults match the project base model: 20 kWh capacity, 50% initial and target SOC, 20–90% SOC bounds, 5 kW charge/discharge limits, 95% efficiencies, 15/10 kW grid limits, and a one-hour interval.

The input is a DataFrame containing the actual and forecast columns listed above. All values must be finite; PV, load, and tariff values must be nonnegative. Numeric `hour` labels must be unique, increasing, and regularly spaced by `time_step_hours`. `reset(seed)` is deterministic. The typed observation includes current actual measurements, terminal SOC target, and a fixed-width window of forecasts for the next intervals with a validity mask; future actual PV/load are not exposed. `BatteryObservation.as_array()` provides a float32 representation for common policy networks.

The action is one signed AC-side battery-power request in kW: positive charges and negative discharges. Projection enforces battery power and SOC bounds, available grid headroom, grid import/export limits, no simultaneous import/export, no simultaneous charge/discharge, and no battery-to-grid export. PV serves local load first; charging uses PV surplus before grid import; discharge can serve local load only. If demand would exceed the grid limit, projection forces the minimum discharge needed to respect that limit even if the request was idle or charging. If load still cannot be supplied within the grid and battery limits, `step` raises `RuntimeError` without advancing the episode; no load shedding is silently introduced.

Per-step reward is negative operating cost using the existing tariff, throughput, and curtailment terms. At episode end, absolute terminal-energy deviation is additionally penalized at a configurable default of 1.0 tariff-cost unit per kWh. This initial weight is a transparent design setting, not an empirically calibrated value; sensitivity analysis is required. The fixed-dispatch scale screen is documented in [`rl_pretraining_design.md`](rl_pretraining_design.md); it does not estimate learned-policy response. SOC bounds remain hard physical constraints, while the terminal target is an objective and is not guaranteed.

The environment records balance residuals, flows, projected actions, costs, and terminal target status in `info`. The tests cover energy updates, state continuity through repeated steps, action projection, physical limits, prohibited modes, causality of forecast observations, infeasible supply, and terminal reward behavior. A Stage 4.18 168-hour input smoke run completed with zero requested battery power and maximum power-balance residual below \(10^{-12}\); this is only an interface/physics smoke test, not a controller comparison.

Run the focused checks from the repository root with `.\.venv\Scripts\python.exe -m pytest -q tests\test_battery_environment.py`.

## Offline GA/PSO/MILP solver pilot

The 24-hour solver pilot evaluates real-coded GA and PSO schedules through
the physical environment and compares them with the existing full-horizon
MILP on the same Stage 4.18 scenario-01 moderate input slice. The
metaheuristics optimize the first \(T-1\) signed battery-power actions; the
last action is repaired toward the common terminal SOC target. Their final
dispatches still pass through the environment's physical action projection.
MILP uses its binary operating-mode formulation and hard terminal equality;
metaheuristic target success is judged within the configured 0.01
percentage-point tolerance.

On this single synthetic case, the optimal MILP objective was 2.689922. With
population 24, 80 iterations, and three seeds, the best GA objective was
2.721538 (1.175% higher) and the best PSO objective was 2.730849 (1.521%
higher). All seven dispatches passed the independent physical validation.
The MILP ran in approximately 0.32 seconds; the GA/PSO runs took
approximately 37–51 seconds each. Detailed per-seed metrics, limitations,
and the exact reproduction command are in
[`optimization_solver_pilot.md`](optimization_solver_pilot.md).

This is an offline full-horizon solver benchmark with access to actual values
for all 24 intervals. It is not evidence that GA or PSO is a better online
controller, and one synthetic case cannot establish general algorithm
rankings. Battery throughput remains a cycling proxy, not a degradation or
lifetime metric.

## Remaining contract gaps

The optimizer and rule-controller tests independently check selected physical equations and operating limits. The Stage 4.21 comparison validator checks SOC continuity/bounds, power and grid limits, PV/load allocation, battery-energy balance, battery/grid mode exclusion, and prohibited battery export. The new environment has an internal deterministic projection but not a separately reusable safety-filter API or adapters for existing controllers.

The environment is not yet integrated with Gymnasium or a training pipeline. There is no forecast-provider abstraction, scenario split, policy normalization specification, RL baseline, or training/validation/test split. Input validation and returned schemas still differ across legacy controllers. Price currency/units and timestamp semantics for non-synthetic data remain unresolved. Infeasible load is explicitly rejected; unreachable terminal targets are reported and penalized but not made safe or guaranteed.

Battery ageing, temperature effects, degradation, stochastic outages, and dynamic power derating are not modeled. Empirical feasibility checks in simulation must not be presented as formal safety guarantees.
