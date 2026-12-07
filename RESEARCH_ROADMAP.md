# Research roadmap

This roadmap follows the observed repository state as of 2026-12-07. It does not presume that RL or MARL will outperform conventional control.

## Current evidence gate

Stage 4.21A.1 and Stage 4.21B are complete in saved outputs. The Stage 4.21B result supports a further v2/v3.1 comparison within the tested synthetic profile family: v3.1 improves terminal-target success, with cost comparisons made only for pairs where both controllers meet the same target. This does not establish real-world robustness, statistical generalization to independent sites, or battery-life gains.

The offline GA/PSO/MILP pilot is also complete for one 24-hour synthetic case. At the 80-iteration budget, all seven dispatches passed physical validation; the MILP was optimal and faster, and neither metaheuristic beat it. This does not establish a general ranking of optimization algorithms. Details and limits are in `docs/optimization_solver_pilot.md`.

The RL pretraining gate now has a frozen scenario-level split and a retrospective terminal-reward scale screen. The screen revalues fixed Stage 4.21B dispatches; it is not evidence about learned-policy response. All scenarios already have conventional-controller results, so the proposed RL test IDs are not study-blind.

Do not launch a larger study until the run manifest, dispatches, validation outputs, and report have been reviewed together. Preserve scenario 01 as a pilot-informed case and report the 19-scenario sensitivity separately.

A Gymnasium adapter and PPO training runner have since passed an integration smoke. The 512-timestep run completed, but all 12 validation episodes missed the terminal SOC target. This is not a learning-quality result and does not justify choosing PPO or its reward settings for a controller comparison.

## Phase 0 — Repository audit (this deliverable)

- [x] Inventory repository structure, source modules, datasets, results, tests, and recent Git history.
- [x] Record completed and incomplete experiment evidence, test status, dataset provenance gaps, and unresolved decisions.
- [x] Create `PROJECT_STATUS.md`, `RESEARCH_ROADMAP.md`, `EXPERIMENT_REGISTRY.md`, `DATASET_DOCUMENTATION.md`, and `DECISIONS_AND_LIMITATIONS.md`.
- [x] Preserve existing results and the dirty nested OpenCEM checkout.
- [ ] Reconcile the OpenCEM local copy with its upstream version and data-use terms before using it.

## Phase 1 — Reproducibility and baseline validation

1. [x] Verified the existing `.venv` uses Python 3.12.10 with PuLP 3.3.2, inside the declared PuLP range. Do not silently change the dependency declaration to match the incompatible global PuLP 4.3.1 install.
2. [x] Ran the full pytest suite in `.venv`: 53 passed, 132 PuLP deprecation warnings after adding the RL and PPO adapter tests.
3. Audit the optimizer, MPC, and rule-based dispatch equations and independent validators against the declared sign convention, units, terminal target, and hard constraints.
4. Confirm baseline input and output hashes and retain existing outputs. Do not rerun fixed-path scripts over non-empty historical directories.
5. Close any validator gaps found in source/tests (including grid import/export mode checks for controllers where not independently asserted).

**Exit gate:** no unresolved physical-balance or safety-check failures; a compatible environment and reproducible baseline commands are documented.

## Phase 2 — Maintain the Stage 4.21A/B evidence

1. Review `results/stage_421A1_v2_v3_v3_1_comparison/pilot_interpretation.md` and the complete Stage 4.21B report/manifest.
2. Keep the primary results and the pilot-excluded sensitivity distinct. Treat the 20 scenarios as correlated controlled perturbations of one synthetic profile, not 20 observed independent sites.
3. Preserve v2 and v3.1 implementations and outputs. No v3.1 selection should be described as universal superiority.
4. If any corrections are needed, regenerate derived summaries from saved dispatches, preserve the original run manifest, and record a separate regeneration record.

## Phase 3 — Verify physical contracts and the initial environment

The base MILP/MPC equations, flow allocation, hard mode limits, Stage 4.18 current-inclusive horizon, and separate v2/v3/v3.1 interfaces are documented in `docs/mathematical_model.md`. An initial deterministic single-agent environment now implements a continuous signed-power action and hard physical projection; dataset and external-validity contracts remain incomplete.

1. Map all rule controllers, parameter dictionaries, input/output schemas, and validators; address the v2/v3/v3.1 horizon-validation inconsistency only in a versioned change, not by rewriting experiment baselines.
2. Write down an explicit one-step model, including conversion losses, PV allocation, load supply, import/export limits, battery mode constraints, and terminal reachability.
3. Identify how forecast information and current measurements enter each decision. A future-actual perturbation regression test now verifies unchanged earlier dispatch for forecast-aware v2, v3, and v3.1; broader non-synthetic timestamp checks remain open.
4. Reconcile price units, timestamps, time resolution, initialization assumptions, and the rule-versus-MPC horizon convention.
5. Add or refine focused physical regression tests. The initial environment is intentionally separate from the historical controllers and results.

**Exit gate:** met for the initial environment implementation by its documented one-step contract and focused tests. Broader timestamp, external-data, and controller-adapter work remains open.

## Phase 4 — Research-grade RL formulation

The first action representation is a continuous signed battery-power request. The initial reward uses operating cost and a configurable terminal SOC deviation penalty; its default weight is a transparent starting point, not a calibrated value. Before training, define the hypothesis and choose a minimal single-agent baseline (for example PPO or SAC), based on the completed observation/action design and available compute.

Completed pretraining preparations:

- [x] Freeze a scenario-level split in `configs/rl_scenario_split.json`, keeping every forecast condition for a scenario in one partition and reserving scenario 01 for pilot-informed development.
- [x] Revalue the saved 360 Stage 4.21B controller trajectories over terminal-penalty weights 0–10. This screens reward scale only; it does not estimate policy adaptation.
- [x] Implement the Gymnasium adapter and an SB3 PPO runner with train-only episode sampling, training-fitted observation normalization, frozen validation normalization, and test-partition exclusion.
- [x] Run a 512-timestep PPO integration smoke and record its actual training episodes and validation metrics. All 12 validation cases missed the terminal SOC target; the smoke is not evidence of learned-policy quality.
- [ ] Run a policy-response penalty sweep on training/validation data after selecting the RL implementation. Do not select weights using test performance.

Specify before training:

- observation/action normalization, algorithm, forecast horizon, and units;
- sensitivity range for the terminal SOC penalty and cost units;
- scenario split, seed count, training budget, checkpoint policy, and convergence metrics;
- paired conventional baselines with matched information assumptions.

Use multiple seeds and report all runs, failures, runtime, constraint outcomes, and uncertainty. Do not tune on test scenarios.

## Phase 5 — Safety and forecast uncertainty

- Test boundary SOC, abrupt net-load changes, forecast errors, grid limits, infeasible terminal targets, and scarce charge/discharge opportunities.
- Distinguish empirical safety from formal guarantees. A reward penalty alone is not a safety mechanism.
- Compare persistence and historical-average forecast baselines before introducing complex forecasting.
- Track residual availability by decision time; prohibit future information leakage.

## Phase 6 — MARL decision gate

Do not split a single dispatch computation into nominal agents merely to label the project MARL. First show a real decentralization or coordination problem with separate responsibilities, local/shared observations, communication assumptions, coupled constraints, and a meaningful centralized single-agent comparison. If that scientific need is absent, continue with single-agent control.

If justified, compare an appropriate centralized-training/decentralized-execution method against the single-agent RL and conventional methods. Select MAPPO, MADDPG, QMIX, or another method only after the action factorization and coordination structure are specified.

## Phase 7 — External validity, statistics, and publication

1. Validate source, licensing, data integrity, timestamps, and units before integrating OpenCEM or any external data.
2. Separate observed-data results from synthetic stress tests.
3. Use paired analyses and scenario-level uncertainty; avoid treating hours or correlated synthetic variants as independent samples.
4. Conduct ablations and sensitivity checks tied to a declared research contribution.
5. Write the manuscript only from validated outputs; qualify all conclusions by dataset and model assumptions.

## Immediate next action

Define a bounded PPO research experiment before training: choose a policy-response reward-weight sweep, number of independent seeds, training budget, checkpoint/evaluation cadence, and validation selection rule. Run only on train scenarios and select from validation metrics; keep the test IDs unused. Treat the current smoke as integration evidence only. Compare against conventional baselines with matched information assumptions only after training stability and terminal-target behavior are assessed. The MILP remains the preferred optimization baseline for the tested case. Do not extend GA/PSO tuning without a concrete reason to prefer derivative-free search, and do not start MARL without a demonstrated decentralization need.
