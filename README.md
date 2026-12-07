# PV–BESS–Grid Energy Management Research

This repository contains deterministic PV–battery–grid optimization and
rule-based energy-management experiments. Most multi-scenario results use
synthetic profiles; they are not field validation or evidence that a learned
controller outperforms MPC.

## Project documentation

- [Project status and repository audit](PROJECT_STATUS.md)
- [Research roadmap](RESEARCH_ROADMAP.md)
- [Experiment registry](EXPERIMENT_REGISTRY.md)
- [Dataset documentation](DATASET_DOCUMENTATION.md)
- [Decisions and limitations](DECISIONS_AND_LIMITATIONS.md)
- [Existing mathematical model and controller contracts](docs/mathematical_model.md)
- [Initial safety-projected battery environment](src/battery_environment.py)

## Latest paired controller study

Stage 4.21B compares the v2 and v3.1 rule-based controllers on 360 paired
dispatches from the Stage 4.18 synthetic profile family. The saved report,
completion record, run manifest, dispatches, and validation outputs are under
`results/stage_421B_v2_v3_1_comparison/`. Review the registry and limitations
before interpreting or reproducing results.

## Optimization solver pilot

The 24-hour offline GA/PSO/MILP pilot uses an existing synthetic Stage 4.18
input. The higher-budget run passed all physical validation checks, while the
MILP remained optimal and faster than either metaheuristic on this case. See
[`docs/optimization_solver_pilot.md`](docs/optimization_solver_pilot.md) for
per-seed results, the reproduction command, and the limits on interpretation.

## RL pretraining gate

A scenario-grouped RL train/validation/test candidate split is recorded in
[`configs/rl_scenario_split.json`](configs/rl_scenario_split.json). A
fixed-dispatch terminal-reward scale screen and the PPO integration smoke are
documented in [`docs/rl_pretraining_design.md`](docs/rl_pretraining_design.md).
The 512-timestep smoke completed its pipeline, but all 12 validation cases
missed terminal SOC; it is not evidence of learning quality or superiority.
Install optional PPO dependencies with
`.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt` before
running `src\train_ppo_battery.py`. Do not use the test scenarios for policy
or reward selection.

## Environment

Install dependencies from `requirements.txt` in an isolated Python
environment. The declared PuLP range is `>=2.8,<4`; an installed PuLP 4.x
version is incompatible with the project manifest. See the project status
report for the latest recorded test outcomes and known limitations.

The initial deterministic environment uses a signed continuous battery-power
action and a hard physical projection. The Gymnasium adapter and PPO training
runner are in `src\gymnasium_battery_env.py` and `src\train_ppo_battery.py`.
Run focused environment tests from the repository root with
`.\.venv\Scripts\python.exe -m pytest -q tests\test_battery_environment.py tests\test_gymnasium_battery_env.py`.