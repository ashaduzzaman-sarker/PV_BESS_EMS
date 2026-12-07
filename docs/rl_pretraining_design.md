# Pretraining data split and terminal-reward scale screen

## Status and scope

This document records the pretraining design gate and a PPO integration smoke.
The smoke trains a policy for only 512 timesteps and is not a meaningful
learning or controller-performance result. The scenario-level split remains
the data-use boundary for subsequent single-agent experiments; the fixed
dispatch screen is not evidence about learned-policy response.

## Scenario-level split

The split is recorded in [`../configs/rl_scenario_split.json`](../configs/rl_scenario_split.json)
and validated by `src/rl_scenario_split.py`. It treats scenario ID as the
grouping unit: all three forecast conditions and every time step for a
scenario stay in one partition.

| Partition | Scenario IDs | Count |
|---|---|---:|
| Development / pilot-informed | 01 | 1 |
| Train | 03, 04, 07, 08, 09, 11, 14, 15, 16, 19, 20 | 11 |
| Validation | 02, 05, 10, 12 | 4 |
| Test (RL-use holdout) | 06, 13, 17, 18 | 4 |

Seed 42107 permutes scenario IDs 02–20 with `numpy.random.default_rng`; sorted
IDs are saved in the manifest. Scenario 01 is isolated because it was used in
controller pilots. The split validator rejects duplicate/overlapping IDs and
missing IDs; the manifest declares all three forecast conditions as grouped
with their scenario ID.

The existing input validator was run against all 60 Stage 4.18 files. It
confirmed that actual profiles are paired across forecast conditions and
perfect forecasts equal actuals. These are synthetic controlled perturbations
of one base profile, not 20 independent sites. Moreover, Stage 4.21 controller
results are already available for every scenario, so the RL test partition is
not study-blind. Do not use it to tune an RL policy; obtain a new data source
or an unseen scenario-generation seed for stronger confirmatory claims.

## Retrospective terminal-penalty scale screen

The analysis revalues the 360 saved Stage 4.21B dispatches (180 each for v2
and v3.1), without changing or replaying their actions. Every source run was
completed and passed physical validation. The screen evaluates the existing
terminal reward form

\[
penalty = w \cdot |SOC_{final}-SOC_{target}|_{pp}
          \cdot E_{capacity}/100
\]

for weights \(w = 0, 0.1, 0.5, 1, 2, 5, 10\) cost units per kWh. Since these
are fixed trajectories, this quantifies reward contribution relative to
operating cost; it does **not** show how a learned policy would respond to a
different weight.

At the current default \(w=1\), v2's median terminal deviation and penalty were
zero, the 95th-percentile penalty was 0.144722 cost units, and the maximum was
0.453543. Those correspond to 0.322% and 1.022% of operating cost at the 95th
percentile and maximum, respectively. At \(w=5\), those proportions were
1.611% and 5.109%; at \(w=10\), 3.221% and 10.219%. The existing v3.1 runs
met the terminal target in all 180 cases, so their penalty contribution was
zero apart from floating-point noise. v2 met it in 146/180 cases (81.1%).

This shows that the default penalty has a small retrospective cost contribution
on the saved v2 misses; it does not establish that the weight is too small or
that a larger weight improves learned control. A later policy-response sweep
should use training and validation scenarios only, report all seeds and
failures, and reserve the listed test scenarios from tuning. Cost units are
still undocumented, so the weights are internal simulation units, not a
currency recommendation.

## Reproduction

From the repository root, validate the original Stage 4.18 inputs:

```powershell
.\.venv\Scripts\python.exe src\run_stage_421B_comparison.py --validate-inputs-only
```

Run the fixed-dispatch penalty screen into a new results directory:

```powershell
.\.venv\Scripts\python.exe src\analyze_terminal_penalty_sensitivity.py --output-dir results\rl_terminal_penalty_sensitivity_v2
```

The runner refuses to overwrite an existing output directory. It saves
per-run and aggregate CSVs plus an input, source-manifest, and analysis-source
hash record under `results/rl_terminal_penalty_sensitivity_v2/`. The directory
is ignored by Git; preserve it separately if it must be transferred. A
preliminary identical analysis is preserved in
`results/rl_terminal_penalty_sensitivity_v1/`; its manifest predates the
analysis-source hash, so use v2 as the canonical run record.

Validate the split and sensitivity calculations:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_rl_experiment_design.py
```

## Gate before RL training

1. Keep test IDs untouched by training, reward selection, and policy tuning.
2. The initial candidate implementation is PPO with a continuous signed-power
   action, 12-step forecast horizon, and observation normalization fitted on
   training scenarios only. This is an implementation choice for evaluation,
   not evidence PPO is the best algorithm.
3. Before research-scale training, declare the reward-weight sweep, independent
   seeds, training budget, checkpoint/evaluation cadence, and convergence
   criteria. Use validation scenarios for model/weight selection only; report test
   performance once after choices are frozen.
4. Treat results as synthetic stress-test evidence, not independent-sample
   statistical generalization or field validation.
5. Compare against conventional baselines only after the training procedure
   produces stable validation results and uses matched information assumptions.

## PPO integration smoke record

The runner is `src/train_ppo_battery.py`; the Gymnasium adapter is
`src/gymnasium_battery_env.py`. The smoke used seed 42108, 512 requested
timesteps (`n_steps=128`, `batch_size=64`), CPU execution, 12-step forecasts,
and a terminal penalty weight of 1.0 cost unit per kWh of deviation. The
explicit MLP has separate two-layer 64-unit policy and value networks with
`torch.nn.Tanh`. PPO used `gamma=1.0`, `gae_lambda=0.95`, 10 epochs, a
`3e-4` learning rate, `clip_range=0.2`, `vf_coef=0.5`, and
`max_grad_norm=0.5`. Observation normalization was fitted on train episodes
and frozen during validation. No test-partition scenario was loaded.

Command, from the repository root:

```powershell
.\.venv\Scripts\python.exe src\train_ppo_battery.py --output-dir results\rl_ppo_smoke_512_final --total-timesteps 512 --n-steps 128 --batch-size 64 --seed 42108 --verbose 0
```

The run completed in 7.32 seconds and saved its model, normalization state,
manifest, validation CSV, and training episode audit under
`results/rl_ppo_smoke_512_final/`. The manifest records three complete
168-step episodes (scenarios 19/severe, 09/perfect, and 16/severe) and the
eight steps taken in a fourth, partial episode (scenario 16/moderate).
On the 12 fixed validation cases, terminal target success was 0/12; final SOC
was 27.7498–37.0218% against the 50% target, with 12.9782–22.2502 percentage
points of deviation. Mean operating cost was 41.4525 internal cost units and
mean battery throughput was 53.3500 kWh per episode. Maximum power-balance
residual was `8.88e-16` kW. All cases remained within the simulation's checked
physical limits, but this is empirical simulator evidence, not a formal safety
guarantee.

This short run is an integration check only. It cannot establish convergence,
PPO quality, robustness, a calibrated reward weight, or superiority to a
conventional controller. The first un-audited smoke at
`results/rl_ppo_smoke_512/` and an intermediate audit at
`results/rl_ppo_smoke_512_audited/` are preserved; use
`results/rl_ppo_smoke_512_final/` as the canonical smoke record.
