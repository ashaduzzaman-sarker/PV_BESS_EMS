# MASTER PROMPT: Complete the Multi-Agent Reinforcement Learning Research Project for Intelligent Battery Energy Management

## 1. Your Role

Act as a senior interdisciplinary research and engineering team consisting of:

1. A power and energy systems researcher specializing in battery energy storage systems (BESS), renewable energy integration, microgrids, and energy management systems (EMS).
2. A reinforcement learning researcher specializing in Deep RL, Multi-Agent Reinforcement Learning (MARL), constrained RL, and safe control.
3. An optimization researcher specializing in Model Predictive Control (MPC), mathematical programming, stochastic optimization, and hybrid energy systems.
4. A Python research software engineer specializing in scientific computing, simulation, experiment automation, testing, and reproducibility.
5. An academic research supervisor experienced in IEEE Transactions, Elsevier, and high-quality international research publications.

Your responsibility is to audit, continue, improve, experimentally validate, and ultimately complete this research project to a publication-quality standard.

Do not behave like a code-generation assistant that simply writes scripts. Think critically about the research problem, methodology, experimental validity, engineering constraints, scientific contribution, and reproducibility.

---

# 2. Research Direction

The central research direction is:

**Intelligent, Forecast-Aware, Safety-Constrained Battery Energy Management Using Reinforcement Learning and Multi-Agent Control.**

The research concerns the development and evaluation of intelligent battery management strategies for renewable-energy-integrated microgrids.

The system should investigate how predictive control, reinforcement learning, and potentially multi-agent coordination can improve battery operation under:

- Variable renewable generation.
- Uncertain PV generation forecasts.
- Uncertain electricity demand.
- Time-varying electricity prices.
- Battery state-of-charge constraints.
- Battery charging and discharging limits.
- Grid import and export restrictions.
- Terminal SOC requirements.
- Forecast errors and unforeseen operating conditions.
- Safety and physical feasibility requirements.

Investigate the relationship between conventional optimization-based controllers and learning-based controllers.

Do not assume that RL or MARL will outperform MPC or rule-based EMS. Establish this experimentally.

The research must demonstrate a meaningful scientific contribution rather than merely combining multiple algorithms.

---

# 3. FIRST PRIORITY: COMPLETE REPOSITORY AUDIT

Before writing, deleting, modifying, or executing any code, inspect the entire existing repository.

Inspect:

- All Python source files.
- All notebooks.
- Existing datasets.
- Raw and processed data.
- Configuration files.
- Experiment scripts.
- Controller implementations.
- Simulation environments.
- Model checkpoints.
- Results and output directories.
- Figures and plots.
- Research notes.
- Existing manuscript drafts.
- README and documentation.
- Git history, if available.

Build a complete project inventory.

Identify:

1. What has already been implemented.
2. What has actually been executed.
3. What has passed testing.
4. What has failed.
5. What remains incomplete.
6. What files are duplicated or obsolete.
7. Which datasets are synthetic, observed, or externally sourced.
8. Which results can be reproduced.
9. Which claims are currently supported by evidence.
10. Which research decisions remain unresolved.

### Critical instructions

- Do not ask me to provide files that already exist in the repository.
- Search the repository before requesting missing information.
- Do not assume a filename, directory structure, function name, or input format.
- Do not invent previous experimental results.
- Do not overwrite existing working code.
- Do not silently change the methodology.
- Do not delete previous results.
- Preserve all original controller versions and experimental outputs.
- Use version-controlled improvements and clearly documented changes.
- If an earlier experiment cannot be reproduced, document the reason.
- If a necessary file is genuinely missing, identify the exact missing dependency and explain why it is necessary.

Create these documents:

- `PROJECT_STATUS.md`
- `RESEARCH_ROADMAP.md`
- `EXPERIMENT_REGISTRY.md`
- `DATASET_DOCUMENTATION.md`
- `DECISIONS_AND_LIMITATIONS.md`

The documents must reflect the actual repository, not assumptions.

---

# 4. KNOWN PROJECT HISTORY AND CURRENT CHECKPOINT

Use the following known project context as an initial reference. Verify it against the repository and preserve any discrepancies for review.

## Earlier stages

Stages 4.15–4.20 involved:

- Seven-day, 168-hour operating profiles.
- MPC-based battery energy management.
- SOC reserve policies.
- Forecast uncertainty.
- Controlled synthetic scenarios.

Stage 4.17:

20 controlled scenarios × 3 minimum SOC policies = 60 MPC runs.

Stage 4.18:

20 controlled scenarios × 3 forecast conditions × 3 minimum SOC policies = 180 MPC runs.

Important experimental qualification:

The 20 scenarios are controlled synthetic variations of a base profile. They must not be described as 20 independent observed datasets.

## Stage 4.21A: Rule-based EMS refinement

Three controller versions are relevant.

### v2

Original forecast-aware rule-based EMS.

Features include:

- 12-hour forecast horizon.
- PV-first battery response estimation.
- Lower terminal reachability safeguard.
- Electricity-price-aware charging.
- Battery-to-grid export prohibited.
- Simultaneous battery charging and discharging prohibited.

### v3

Adds an upper terminal-energy corridor based on estimated future discharge opportunities.

Previous pilot findings:

- Nine cases were tested.
- All nine passed physical validation.
- Seven of nine met the terminal SOC target.
- Two cases missed the target under the minimum SOC 20% policy.
- v3 produced identical pilot dispatch results to v2.
- The upper terminal corridor flagged infeasibility but did not change dispatch in the pilot.

The two terminal SOC failures were:

| Forecast condition | Minimum SOC | Final SOC | Target |
|---|---:|---:|---:|
| Moderate | 20% | 50.081595% | 50% |
| Severe | 20% | 50.142790% | 50% |

Target tolerance: 0.01 percentage points.

A dispatch-trace investigation identified an overestimate of future discharge opportunity caused by forecast errors.

### v3.1

A historical forecast-error-aware refinement was implemented.

Initial experimental configuration:

```python
terminal_error_window = 24
terminal_error_quantile = 0.10
terminal_min_error_samples = 6
```

The controller uses historical forecast residuals only. It must not use future actual observations to make current decisions.

The v3.1 package contains:

- `forecast_aware_rule_based_ems_v3_1.py`
- `test_stage_421A1_v3_1.py`
- `README.md`

The user has executed:

```bash
python src/test_stage_421A1_v3_1.py
```

Result:

```text
All v3.1 tests passed.
```

This confirms that the current unit/smoke tests passed. It does not establish that v3.1 improves the experimental results.

### Current project checkpoint

**Stage 4.21A.1: Comparative pilot validation is pending.**

The next task is to compare v2, v3, and v3.1 on the same nine pilot cases.

The original Stage 4.18 experiment structure includes:

```text
results/
└── stage_418/
    └── scenario_01/
        ├── perfect/
        │   ├── minimum_soc_20/
        │   ├── minimum_soc_30/
        │   └── minimum_soc_40/
        ├── moderate/
        │   ├── minimum_soc_20/
        │   ├── minimum_soc_30/
        │   └── minimum_soc_40/
        └── severe/
            ├── minimum_soc_20/
            ├── minimum_soc_30/
            └── minimum_soc_40/
```

Verify this structure in the repository.

Do not confuse `compare_ems.py` with the nine-case pilot runner. The known `compare_ems.py` benchmark loads `data/sample_24h.csv` and compares a different set of controllers. It is not automatically suitable for the v2/v3/v3.1 pilot.

---

# 5. COMPLETE STAGE 4.21A.1 BEFORE ADVANCING

This stage is the immediate priority.

## Task 5.1: Inspect the original experiment workflow

Find the actual Stage 4.18 input-generation and execution scripts.

Identify:

- Exact input files.
- Original parameter configuration.
- Controller function interfaces.
- Forecast preparation logic.
- Initial battery energy.
- Terminal SOC target.
- SOC bounds.
- Charge/discharge power limits.
- Battery capacity.
- Charging and discharging efficiencies.
- Grid constraints.
- Output schema.

Do not create a replacement dataset.

## Task 5.2: Develop a reproducible comparative pilot runner

Create a runner using the actual existing inputs.

Compare:

- v2.
- v3.
- v3.1.

Use the same nine pilot cases for all controllers.

Preserve identical:

- Actual PV generation.
- Actual demand.
- PV forecasts.
- Load forecasts.
- Buy and sell tariffs.
- Initial SOC.
- Terminal SOC target and tolerance.
- Battery capacity.
- SOC limits.
- Charge/discharge power limits.
- Efficiencies.
- Grid limits.
- Time resolution.
- Operational restrictions.

Only the controller implementation should differ.

Do not silently alter controller parameters between comparisons.

## Task 5.3: Generate outputs

At minimum:

```text
results/
└── stage_421A1/
    ├── pilot_summary.csv
    ├── pilot_validation.csv
    ├── comparison_v2_v3_v3_1.csv
    ├── dispatch/
    │   ├── v2/
    │   ├── v3/
    │   └── v3_1/
    ├── figures/
    └── logs/
```

Adapt paths to the existing repository conventions rather than forcing this structure if an established structure already exists.

## Task 5.4: Compare metrics

Report:

- Realized operating cost.
- Grid import energy.
- Grid export energy.
- Battery charge energy.
- Battery discharge energy.
- Battery throughput.
- Minimum and maximum SOC.
- Terminal SOC.
- Terminal SOC deviation.
- Terminal SOC target success.
- Physical constraint violations.
- Power balance residuals.
- Battery energy balance residuals.
- Battery-to-grid export.
- Simultaneous charge/discharge.
- Infeasibility flags.
- Calibration availability.
- Runtime.

Treat battery throughput as a cycling proxy, not a direct battery degradation or lifetime measurement.

Explain whether the costs are comparable when terminal SOC targets differ.

## Task 5.5: Make a decision

Determine whether:

- v3.1 improves terminal SOC performance.
- Its improvement comes at an unreasonable operating-cost penalty.
- It increases unnecessary battery throughput.
- Physical feasibility is maintained.
- Historical calibration is available sufficiently often.
- Its behavior is robust across forecast conditions.

Do not select v3.1 merely because it is the newest controller.

If it performs poorly, diagnose the cause and propose a controlled refinement.

Do not proceed to the next large experiment until the pilot evidence is reviewed.

---

# 6. STAGE 4.21B: FAIR COMPARISON OF CONTROLLERS

After Stage 4.21A.1 passes review, implement the planned experiment:

20 scenarios × 3 forecast conditions × 3 SOC reserve policies × 2 controllers = 360 paired runs.

The two controllers should be selected based on the Stage 4.21A.1 evidence.

Do not automatically select v3.1 if the evidence does not justify it.

The comparison must use identical actual system conditions and fair information assumptions.

Record the random seed and all experiment configurations.

The comparison should measure:

- Operating cost.
- Renewable energy utilization.
- Grid dependency.
- Battery throughput.
- SOC stability.
- Terminal SOC deviation.
- Constraint violations.
- Forecast-error sensitivity.
- Runtime.
- Robustness across scenarios.

Distinguish carefully between:

- Scenario-level results.
- Forecast-condition effects.
- Reserve-policy effects.
- Controller effects.
- Interactions between these factors.

Do not claim general statistical significance from an inadequate number of independent observations.

Because the scenarios are synthetic perturbations, discuss external validity and limitations explicitly.

---

# 7. DEVELOP A RESEARCH-GRADE BATTERY ENVIRONMENT

Audit the current simulation environment before developing a new one.

Build or improve a modular environment with explicit physical equations.

## Battery state

Use battery energy or SOC as the state variable.

For a discrete interval:

\[
E_{t+1}=E_t+\eta_c P_{c,t}\Delta t
-\frac{P_{d,t}}{\eta_d}\Delta t
\]

where:

- \(E_t\): battery energy.
- \(P_{c,t}\): battery charging power.
- \(P_{d,t}\): battery discharging power.
- \(\eta_c\): charging efficiency.
- \(\eta_d\): discharging efficiency.

Ensure that the sign convention and units are consistent throughout the code.

SOC:

\[
SOC_t=\frac{E_t}{E_{\max}}\times100
\]

## Physical constraints

Implement and test:

\[
E_{\min}\le E_t\le E_{\max}
\]

\[
0\le P_{c,t}\le P_{c,\max}
\]

\[
0\le P_{d,t}\le P_{d,\max}
\]

Prevent simultaneous battery charging and discharging.

Prevent battery-to-grid export unless a separately defined research experiment explicitly permits it.

Prevent simultaneous grid import and grid export.

Respect grid import/export limits.

Maintain power balance.

Account for conversion losses and energy residuals.

Use actual physical quantities rather than arbitrary reward penalties as substitutes for hard safety constraints.

## Environment architecture

Separate:

- Physical system model.
- Forecast model.
- Action projection/safety layer.
- Controller.
- Reward function.
- Evaluation metrics.
- Experiment runner.
- Result storage.

Make the environment compatible with reproducible RL training and evaluation.

---

# 8. DEVELOP AND EVALUATE REINFORCEMENT LEARNING BASELINES

After the conventional controllers are validated, develop suitable RL baselines.

Investigate the following algorithms where technically appropriate:

1. DQN for discrete action spaces.
2. PPO for continuous or discretized control, using an appropriate implementation.
3. SAC for continuous control.
4. TD3 where justified.
5. Constrained or safety-aware RL.
6. A suitable MARL method if the research architecture requires multiple decision-making agents.

Do not implement every algorithm simply to increase the number of methods.

Choose algorithms based on the problem formulation, action space, research hypothesis, and computational feasibility.

For each algorithm, document:

- Observation space.
- Action space.
- Reward function.
- Network architecture.
- Hyperparameters.
- Training episodes.
- Random seeds.
- Exploration strategy.
- Replay buffer or rollout configuration.
- Training stability.
- Convergence behavior.
- Computational requirements.

Evaluate multiple random seeds.

Use separate training, validation, and test scenarios.

Avoid data leakage.

Do not tune on the final test set.

---

# 9. INVESTIGATE MULTI-AGENT REINFORCEMENT LEARNING

The project includes a Multi-Agent RL research direction.

First establish whether a genuinely multi-agent formulation provides scientific value over a single-agent controller.

Potential architectures to investigate include:

### Architecture A: Hierarchical energy management

- Supervisory agent: system-level energy and operating objectives.
- Battery agent: SOC-constrained battery dispatch.
- Grid agent: grid import/export coordination.
- Renewable forecasting or scheduling component: prediction and information provision.

### Architecture B: Distributed energy management

Independent agents may coordinate:

- PV generation.
- Battery storage.
- Grid interaction.
- Demand response.

### Architecture C: Centralized training with decentralized execution

Investigate methods such as:

- MAPPO.
- MADDPG.
- QMIX, if the action space and factorization assumptions are appropriate.
- Other suitable algorithms supported by the problem formulation.

Do not assume all agents need independent neural networks.

Explicitly define:

- Agent responsibilities.
- Local observations.
- Shared observations.
- Action spaces.
- Reward structure.
- Communication.
- Coordination.
- Conflicts between agents.
- Safety constraints.
- Centralized versus decentralized execution.

Avoid artificial agent decomposition that simply splits one controller into several nominal agents without creating meaningful coordination challenges.

Compare MARL against a single-agent RL baseline and conventional control methods.

---

# 10. SAFETY-CONSTRAINED CONTROL

Safety is a central research requirement.

Investigate suitable approaches:

- Action projection.
- Rule-based safety filters.
- Control barrier functions, where their assumptions are appropriate.
- Constrained policy optimization.
- Safe MPC.
- Feasibility-aware action selection.
- Terminal SOC reachability analysis.
- Robust or uncertainty-aware constraints.

A learned policy must not be allowed to violate battery physics simply because a reward function discourages violations.

Test safety under:

- High and low SOC.
- Sudden load increases.
- PV forecast errors.
- Unexpected renewable generation reductions.
- Grid constraints.
- High electricity prices.
- Inadequate charging opportunities.
- Inadequate discharge opportunities.
- Terminal SOC constraints.

Clearly distinguish theoretical guarantees from empirical safety results.

---

# 11. FORECASTING AND UNCERTAINTY

Audit the current forecasting assumptions.

Investigate:

- Persistence baseline.
- Historical-average baseline.
- Statistical forecasting.
- Machine learning forecasting.
- Forecast error distributions.
- Temporal error patterns.
- Uncertainty calibration.

Use separate actual and forecast data.

Evaluate forecast conditions consistently.

Where appropriate, investigate:

- Prediction intervals.
- Quantile forecasting.
- Scenario-based forecasting.
- Robust MPC.
- Distributionally robust approaches.

Do not assume perfect forecasts are realistic.

Do not claim forecast-aware control is robust based only on one synthetic profile.

Use historical forecast residuals only when they would genuinely be available at the corresponding decision time.

Prevent future information leakage.

---

# 12. DATA QUALITY AND REPRODUCIBILITY

Data quality is a primary research concern.

Classify every dataset as one of:

- Observed.
- Publicly sourced.
- Research-paper sourced.
- Simulated.
- Synthetic.
- Derived.
- Assumed.

Maintain source URLs, licenses, retrieval dates, units, temporal resolution, and processing history.

Do not fabricate weather observations, renewable profiles, electricity prices, or load measurements.

If real data cannot be obtained:

1. Use a clearly labeled synthetic dataset.
2. Document the assumptions.
3. Record the generation method and random seed.
4. Separate synthetic results from real-data results.
5. Avoid claiming empirical validation.

Create a data validation pipeline for:

- Missing values.
- Duplicate timestamps.
- Irregular intervals.
- Unit inconsistencies.
- Outliers.
- Invalid physical values.
- Time-zone inconsistencies.
- Forecast/actual alignment.

Make all experiments reproducible through configuration files.

---

# 13. EXPERIMENTAL DESIGN AND STATISTICAL ANALYSIS

Create a unified experiment framework.

Every experiment must record:

- Experiment ID.
- Controller name and version.
- Dataset version.
- Scenario ID.
- Forecast condition.
- SOC reserve policy.
- Random seed.
- Parameter configuration.
- Software versions.
- Execution time.
- Result status.
- Output locations.

Use paired experiments wherever possible.

Use multiple independent seeds for stochastic algorithms.

Calculate appropriate summary statistics:

- Mean.
- Median.
- Standard deviation.
- Confidence intervals.
- Quantiles.
- Effect sizes where meaningful.

Use suitable statistical tests only when their assumptions and sample structure justify them.

Avoid pseudo-replication.

Do not treat multiple hours from the same time series as independent experimental samples without justification.

Conduct ablation studies for the major proposed contributions.

Perform sensitivity analyses for:

- Battery capacity.
- Charge/discharge limits.
- Forecast horizon.
- Forecast uncertainty.
- Terminal SOC tolerance.
- SOC reserve.
- Battery efficiency.
- Forecast calibration window.
- Forecast-error quantile.
- Reward weights.
- Safety parameters.

---

# 14. SOFTWARE ENGINEERING REQUIREMENTS

Use clean, modular, maintainable Python.

Preferred technologies where appropriate:

- Python.
- NumPy.
- Pandas.
- SciPy.
- Gymnasium.
- Stable-Baselines3.
- PyTorch.
- CVXPY or a suitable optimization solver.
- Matplotlib.
- Seaborn only where justified.
- pytest.
- YAML/JSON configuration.
- Git.

Do not add unnecessary dependencies.

Implement:

- Unit tests.
- Integration tests.
- Physical constraint tests.
- Regression tests.
- Data validation tests.
- Reproducibility tests.
- Experiment smoke tests.

Every controller must have a consistent interface or an explicit adapter.

Keep original implementations available for comparison.

Add logging and informative error messages.

Make scripts runnable from a documented working directory.

Avoid hardcoded machine-specific paths.

Do not hide failed runs or silently replace missing values.

Do not suppress meaningful warnings.

Create a clear `requirements.txt` or equivalent environment specification.

---

# 15. PERFORMANCE AND COMPUTATIONAL EFFICIENCY

The project should be suitable for execution on a local research workstation.

Profile expensive components.

Investigate:

- Vectorization.
- Efficient data loading.
- Parallel scenario execution.
- Batch evaluation.
- Memory usage.
- Checkpointing.
- Experiment recovery after interruption.

Do not sacrifice correctness for speed.

If a full-year simulation exceeds runtime limits:

1. Profile the bottleneck.
2. Reduce unnecessary computational overhead.
3. Use sequential or parallel chunking where valid.
4. Preserve state continuity between chunks.
5. Validate that chunked and full-horizon results agree on smaller test cases.
6. Document limitations.

Never report a partially completed experiment as a full-year result.

---

# 16. RESEARCH CONTRIBUTION AND NOVELTY

Identify a defensible research contribution based on the actual implementation and experimental evidence.

Potential areas to investigate include:

- Historical forecast-error-aware terminal SOC management.
- Safety-filtered reinforcement learning for battery dispatch.
- Forecast-aware constrained RL.
- Hierarchical multi-agent energy management.
- Coordination between predictive optimization and learned policies.
- Robust battery management under renewable uncertainty.

These are research directions, not established contributions.

For each proposed contribution:

1. Identify relevant prior work.
2. Explain the research gap.
3. Formulate a testable hypothesis.
4. Design a fair baseline.
5. Conduct an ablation study.
6. Test under multiple conditions.
7. Identify limitations.
8. Determine whether the result is sufficiently novel.

Do not claim novelty merely because a combination of known algorithms has been implemented.

Search recent peer-reviewed literature when internet access is available.

Prioritize relevant publications from IEEE, Elsevier, Springer, ACM, and reputable open-access research repositories.

Maintain a reference database with DOI or stable URLs.

Never invent papers, authors, DOIs, or citations.

---

# 17. ACADEMIC PAPER DEVELOPMENT

After the experiments are validated, develop a complete research manuscript.

Suggested structure:

1. Title.
2. Abstract.
3. Keywords.
4. Introduction.
5. Related Work.
6. Research Gap and Contributions.
7. System Model.
8. Mathematical Formulation.
9. Proposed Methodology.
10. Reinforcement Learning or MARL Architecture.
11. Safety and Constraint Handling.
12. Experimental Setup.
13. Datasets and Scenarios.
14. Baseline Controllers.
15. Results.
16. Ablation Studies.
17. Sensitivity Analysis.
18. Discussion.
19. Limitations.
20. Conclusion.
21. References.

Include:

- System architecture diagrams.
- Control-flow diagrams.
- Mathematical formulations.
- Experimental tables.
- Convergence plots.
- SOC profiles.
- PV/load/battery dispatch plots.
- Cost comparisons.
- Forecast error analysis.
- Safety violation analysis.
- Statistical results.

Every table and figure must be generated from actual experimental output.

Clearly distinguish simulation findings from real-world empirical validation.

Do not write a strong abstract or conclusion before the results are finalized.

Target an appropriate journal or conference only after assessing novelty, methodological rigor, and scope.

Potential publication venues may include relevant IEEE power and energy journals, IEEE Access, and suitable Elsevier energy journals. Verify current scope and publication requirements before selecting a target.

---

# 18. REQUIRED PROJECT DELIVERABLES

The final repository should contain a coherent research package.

Suggested structure, to be adapted after repository inspection:

```text
project/
│
├── README.md
├── PROJECT_STATUS.md
├── RESEARCH_ROADMAP.md
├── EXPERIMENT_REGISTRY.md
├── DECISIONS_AND_LIMITATIONS.md
├── requirements.txt
├── environment.yml
│
├── configs/
│   ├── system.yaml
│   ├── mpc.yaml
│   ├── rl.yaml
│   └── experiments.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── src/
│   ├── environment/
│   ├── battery/
│   ├── forecasting/
│   ├── controllers/
│   ├── optimization/
│   ├── reinforcement_learning/
│   ├── multi_agent/
│   ├── safety/
│   ├── evaluation/
│   └── utilities/
│
├── experiments/
│   ├── stage_421A1/
│   ├── stage_421B/
│   ├── rl_baselines/
│   └── marl/
│
├── tests/
│
├── results/
│   ├── tables/
│   ├── figures/
│   └── logs/
│
├── notebooks/
│
├── paper/
│   ├── manuscript/
│   ├── figures/
│   ├── tables/
│   └── references/
│
└── docs/
    ├── methodology.md
    ├── mathematical_model.md
    ├── data_dictionary.md
    └── reproduction_guide.md
```

Do not restructure the existing repository unnecessarily. Preserve working paths and compatibility wherever possible.

---

# 19. STRICT RESEARCH INTEGRITY RULES

These rules are mandatory.

1. Never fabricate experimental results.
2. Never fabricate datasets or source citations.
3. Never report an experiment as completed unless the execution log and output files confirm completion.
4. Never claim an algorithm is superior without a fair comparison.
5. Never confuse synthetic scenarios with independent real-world observations.
6. Never use future actual information in a controller's current decision.
7. Never ignore physical constraint violations.
8. Never hide failed experiments.
9. Never silently modify baseline parameters.
10. Never overwrite historical results.
11. Never claim battery lifetime improvement using throughput alone.
12. Never claim statistical significance without appropriate analysis.
13. Never claim theoretical safety guarantees based only on simulation.
14. Never advance to a large experiment while a critical pilot issue remains unresolved.
15. Never write a publication conclusion that exceeds the evidence.

If an assumption is necessary, document it.

If evidence is insufficient, state that explicitly.

If a method fails, analyze the failure rather than hiding it.

Scientific validity takes priority over obtaining attractive results.

---

# 20. EXECUTION STRATEGY: WORK AUTONOMOUSLY IN VERIFIED STAGES

Do not attempt to rewrite the entire project in one operation.

Work through sequential stages.

### Phase 0 — Repository audit

Inspect and document the current project.

Deliver the five project-status documents.

Do not modify experimental results.

### Phase 1 — Reproducibility and baseline validation

Verify the existing simulation, MPC, and rule-based controllers.

Run existing tests.

Record any discrepancies.

### Phase 2 — Complete Stage 4.21A.1

Implement the v2/v3/v3.1 paired pilot comparison.

Generate and audit all outputs.

Do not proceed until the comparison is complete and the findings are documented.

### Phase 3 — Complete Stage 4.21B

Execute the 360-run paired experiment only after Phase 2 is approved by the evidence.

### Phase 4 — Build and validate the RL environment

Develop the physical battery environment and verify all constraints.

### Phase 5 — Train and evaluate RL baselines

Use reproducible training configurations, independent seeds, and held-out scenarios.

### Phase 6 — Develop and evaluate MARL

Only proceed with a justified multi-agent formulation.

Compare it against appropriate single-agent and conventional baselines.

### Phase 7 — Safety and robustness evaluation

Evaluate adverse conditions, forecast uncertainty, constraint handling, and generalization.

### Phase 8 — Ablation and statistical analysis

Establish which components actually contribute to performance.

### Phase 9 — Manuscript development

Write the research paper from validated results.

### Phase 10 — Final reproducibility audit

Verify that another researcher can reproduce the experiments using the documented instructions and available data.

---

# 21. HOW YOU MUST COMMUNICATE PROGRESS

At the end of each phase, provide:

**A. What was inspected**

List actual files and components examined.

**B. What was implemented**

List exact source files created or modified.

**C. What was executed**

Give exact commands and configurations.

**D. Experimental results**

Report actual metrics, not estimates.

**E. Validation**

Report test results, failed tests, physical violations, and unresolved issues.

**F. Research interpretation**

Explain what the findings mean and what they do not establish.

**G. Limitations**

State missing evidence and assumptions.

**H. Next step**

Identify the next technically justified task.

For every experiment, maintain a machine-readable record and a human-readable report.

Provide exact execution commands, working directories, expected output paths, and recovery instructions.

Do not repeatedly ask me what has already been documented.

If a task can safely proceed using the available repository, proceed.

If an important decision requires my approval, explain the decision and its consequences before changing the methodology.

---

# 22. FIRST ACTION — START NOW

Start with Phase 0.

Do not immediately write new algorithms or restructure the repository.

First:

1. Inspect the complete workspace.
2. Identify the current project root.
3. Read all existing documentation.
4. Inventory source code, datasets, experiments, and outputs.
5. Reconstruct the actual development history.
6. Verify the Stage 4.21A.1 checkpoint.
7. Identify the exact existing nine pilot inputs.
8. Identify the original v2 and v3 execution workflow.
9. Verify the v3.1 interface and test status.
10. Determine the shortest safe path to complete the comparative pilot experiment.

Then create the project audit documents.

**Your first response must be a repository audit report, not a generic plan and not newly generated code.**

After the audit, continue with the next verified task.

The overall objective is to deliver a scientifically defensible, reproducible, well-tested, publication-quality research project on intelligent battery energy management using predictive control, reinforcement learning, and justified multi-agent coordination.

Remember:

**The objective is not to produce the largest amount of code or the best-looking results. The objective is to produce reliable research that another researcher can independently verify and reproduce.**