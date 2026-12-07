# Experiment registry

This registry distinguishes saved evidence from directory names or plans. Results live under `results/`; the root `.gitignore` excludes `results/` and `data/`, so the outputs are present locally but are not part of the root repository's tracked Git files.

The historical stages do not all have one standardized run manifest containing software versions, source hashes, and per-run provenance. For older stages, the registry is reconstructed from the current scripts, CSV outputs, and saved audit reports; where completeness was not independently established by those records, it is labeled historical rather than presumed complete.

## Stage and study index

| Stage / study | Source or entry point | Design and current evidence | Status |
|---|---|---|---|
| Initial sample EMS | `src/ems_optimizer.py`, `src/compare_ems.py` | 24-hour sample profile; MILP and controller comparison outputs at the root of `results/` | Historical outputs present; provenance of base profile and price units undocumented |
| Forecast study v1 | `src/generate_forecast_data.py`, `src/compare_ems_forecast.py` | 24-hour perfect/moderate/severe forecast variants | Historical output directory present |
| Stages 4.14 / 4.14C / 4.14D / 4.14E | `src/run_stage_414.py`, `src/run_stage_414c.py`, `src/run_stage_414d.py`, `src/run_stage_414e.py` and forecast/tariff generators | Forecast and tariff experiments; diagnostic and result CSVs preserved in `data/forecasts/` and `results/` | Historical files present; re-audit exact matrices before reuse |
| Stage 4.15 | `src/generate_multiday_data_415.py`, `src/run_stage_415.py` | One seven-day, 168-hour synthetic profile and MPC baseline | Historical outputs present; reproduced in later cross-stage synthesis |
| Stage 4.16 | `src/run_stage_416.py` | Three minimum-SOC policies on the Stage 4.15 profile | Historical outputs present; reproduced in later cross-stage synthesis |
| Stage 4.17 | `src/generate_multiday_data_417.py`, `src/run_stage_417.py` | 20 controlled synthetic scenarios × 3 reserve policies = 60 MPC runs | Summary and validation files present; 60-run design reported |
| Stage 4.18 | `src/generate_forecast_data_418.py`, `src/run_stage_418.py` | 20 scenarios × 3 forecast conditions × 3 reserves = 180 MPC runs | Summary, paired analyses, and validation files present; 180/180 passed in saved audit |
| Stage 4.19 | `src/run_stage_419.py` | Reproducibility audit of Stage 4.18, including paired scenario and interaction recomputation | Report records 180/180 validation passes and exact reproduction of stored interaction differences |
| Stage 4.20A/B | `src/run_stage_420a.py`, `src/run_stage_420b.py` | Research synthesis and cross-stage comparison | Two reports and generated figures present; interpretation limits documented |
| Stage 4.21 initial pilot | `src/test_stage_421_controller.py` | Scenario 01 rule-based pilot | Historical CSV outputs present in `results/stage_421_pilot/` |
| Stage 4.21A.1 v3 pilot | `src/test_stage_421A1_controller.py` | Scenario 01 × 3 forecasts × 3 reserves, v3 | Historical CSV outputs present in `results/stage_421A1_v3_pilot/` |
| Stage 4.21A.1 controller comparison | `src/compare_stage_421A1_controllers.py` | v2, v3, v3.1 on the same nine Stage 4.18 scenario-01 cases; 27 dispatches | Complete; 27/27 physical checks passed; interpretation report present |
| Stage 4.21B paired comparison | `src/run_stage_421B_comparison.py` | 20 scenarios × 3 forecast conditions × 3 reserves × v2/v3.1 = 360 dispatches | Complete; see the run record below |
| Optimization solver pilot | `src/run_optimization_benchmark.py` | Offline 24-hour MILP versus GA/PSO on scenario 01 moderate; initial 40-iteration and follow-up 80-iteration runs, each with three seeds per metaheuristic | Complete pilot; 7/7 higher-budget dispatches passed physical validation; results and interpretation in `docs/optimization_solver_pilot.md` |
| RL pretraining design gate | `configs/rl_scenario_split.json`, `src/rl_scenario_split.py`, `src/analyze_terminal_penalty_sensitivity.py` | Scenario-level train/validation/test assignment; retrospective reward-scale screen over 360 saved Stage 4.21B dispatches | Design and fixed-dispatch screen complete; the PPO integration smoke is recorded separately; no policy-response experiment |
| PPO integration smoke | `src/gymnasium_battery_env.py`, `src/train_ppo_battery.py` | Seed 42108; 512 requested timesteps; 11 training scenarios; validation on 4 scenarios × 3 forecast conditions; test partition excluded | Integration smoke complete; 12/12 validation episodes missed the 50% terminal SOC target. Not evidence of learning quality or controller superiority. |
| Empty Stage 4.21 attempt directories | N/A | `stage_421a_full_study_v1`, `stage_421a_pilot_v2/v3/v4`, `stage_421a_terminal_calibration_v1`, `stage_421a_terminal_crossfit_v1` | Empty at audit time; not evidence of completed experiments |

The Stage 4.17 and Stage 4.18 scenarios are deterministic controlled perturbations derived from a common 24-hour base profile. They must not be counted as independent observed datasets or pooled across stages as independent samples.

## Stage 4.21A.1 and 4.21B run records

| Experiment ID | Inputs / parameters | Outputs | Result |
|---|---|---|---|
| `stage_421A1_v2_v3_v3_1_comparison` | Stage 4.18 scenario 01; perfect/moderate/severe; 20%, 30%, 40% reserve; common physical parameters and 12-hour controller horizon; v3.1 residual window 24, quantile 0.10, minimum 6 samples | `results/stage_421A1_v2_v3_v3_1_comparison/` | 27/27 physical passes; target success v2 7/9, v3 7/9, v3.1 9/9. Eligible cost comparisons only where both meet the same target. |
| `stage_421B_v2_v3_1_comparison` | `data/forecasts/stage_418/scenario_XX/{perfect,moderate,severe}.csv`; scenarios 1–20; reserve 20/30/40%; common inputs and 50% terminal target with 0.01 percentage-point tolerance; v3.1 residual parameters as in pilot | `results/stage_421B_v2_v3_1_comparison/` | 360/360 dispatches and physical validations passed; terminal target success v2 146/180 and v3.1 180/180; 146 cost-eligible pairs. |

Stage 4.21B includes a machine-readable run registry, source/input hashes, completion status, saved dispatches, validation report, summary tables, figures, and a human-readable report. The saved forecast provenance check reproduces all 60 forecast files from `src/generate_forecast_data_418.py` using seed `41800 + scenario_id * 1009`; the inherited CSV `forecast_seed` field is tracked separately.

The solver pilot uses `data/forecasts/stage_418/scenario_01/moderate.csv`, first 24 hourly rows, marked synthetic. Its 80-iteration follow-up saved the objective summary, convergence trace, independent validation, dispatches, source/input hashes, optimizer settings, and software versions in `results/optimization_algorithm_benchmark_80iter/`; the initial 40-iteration run remains preserved at `results/optimization_algorithm_benchmark/`. Both use actual full-horizon values and are offline solver comparisons, not online-controller evaluations. The MILP was optimal and faster on this one case; neither metaheuristic beat it. See the report for the per-seed metrics and limitations.

The RL pretraining gate reserves scenario 01 for development and groups all three forecast conditions by scenario ID. Its train/validation/test IDs are frozen in `configs/rl_scenario_split.json`; Stage 4.21 results exist for all IDs, so the test split is not study-blind. The fixed-dispatch reward-scale screen reuses the 360 completed, physically validated Stage 4.21B summaries; the canonical provenance-complete output is in `results/rl_terminal_penalty_sensitivity_v2/`. An identical preliminary analysis remains preserved in `results/rl_terminal_penalty_sensitivity_v1/` with a less complete manifest. Neither output estimates learned-policy response. See `docs/rl_pretraining_design.md`.

The canonical PPO smoke output is `results/rl_ppo_smoke_512_final/` (ignored by Git). Its manifest records code/input hashes, software versions, PPO hyperparameters, complete and partial training-episode selections, and the test-exclusion flag. It completed in 7.32 seconds with Python 3.12.10, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, and CPU PyTorch 2.15.0. All 12 validation terminal SOCs were 27.75–37.02% against the 50% target; maximum power-balance residual was `8.88e-16` kW. Of 512 requested timesteps, three 168-hour episodes completed and eight steps were taken in a fourth episode. These results verify pipeline integration and physical projection, not policy quality, convergence, or reward calibration.

## Metric and comparison rules

- Stage 4.21B cost differences are eligible only if both members of a pair pass physical validation and meet the same 50% terminal SOC target within 0.01 percentage points.
- Results with terminal-target failure are retained but are not treated as cost-equivalent pairs.
- Different minimum-reserve factor cells are summarized separately.
- Battery throughput is a cycling proxy, not a degradation or lifetime measurement.
- No statistical-significance claim is made from the 20 correlated synthetic variants. Scenario 01 informed controller selection, so the pilot-excluded sensitivity is reported separately.

## Reproduction / recovery notes

- Stage 4.21B report: `results/stage_421B_v2_v3_1_comparison/stage_421B_report.md`.
- Machine-readable completion: `completion_status.json`; source/input manifest: `run_manifest.json`; post-run audit: `analysis_regeneration.json`.
- Focused test command previously run: `python -m pytest tests\test_stage_421B_comparison.py -q` (4 passed).
- Input validation command previously run: `python src\run_stage_421B_comparison.py --validate-inputs-only`.
- Higher-budget solver pilot command: `.\.venv\Scripts\python.exe src\run_optimization_benchmark.py --output-dir results\optimization_algorithm_benchmark_80iter --population-size 24 --iterations 80`.
- RL pretraining gate tests: `.\.venv\Scripts\python.exe -m pytest -q tests\test_rl_experiment_design.py`.
- Fixed-dispatch reward-scale screen: `.\.venv\Scripts\python.exe src\analyze_terminal_penalty_sensitivity.py --output-dir results\rl_terminal_penalty_sensitivity_v2`.
- PPO integration smoke (requires optional dependencies from `requirements-rl.txt`): `.\.venv\Scripts\python.exe src\train_ppo_battery.py --output-dir results\rl_ppo_smoke_512_final --total-timesteps 512 --n-steps 128 --batch-size 64 --seed 42108 --verbose 0`.
- Do not rerun a fixed-output script into a non-empty result directory. Use the runner's documented resume/analysis-regeneration path only when manifest and source hashes match; preserve the saved original execution manifest.
- Existing result directories are ignored by Git. Back up or archive results separately if they must be transferred.
