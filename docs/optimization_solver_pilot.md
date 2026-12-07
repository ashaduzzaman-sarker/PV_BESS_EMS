# GA, PSO, and MILP solver pilot

## Purpose and scope

This is a paired, offline 24-hour solver comparison on the first 24 rows of
`data/forecasts/stage_418/scenario_01/moderate.csv`. The profile is synthetic
and belongs to the existing Stage 4.18 scenario family. All methods use the
same PV, load, tariffs, battery configuration, objective, and horizon. They
have access to the actual values for the full horizon; this is a solver
benchmark, not a causal online-controller comparison or evidence of forecast
robustness.

The shared system configuration is 20 kWh, initial/target SOC 50%, SOC bounds
20–90%, charge/discharge limits 5 kW, efficiencies 0.95/0.95, grid
import/export limits 15/10 kW, and a one-hour interval. Terminal SOC is
assessed to 0.01 percentage-point tolerance. MILP enforces terminal equality;
GA and PSO repair the last action toward the target and are marked feasible
within that tolerance. All methods use the same operating-cost objective,
including the repository's throughput and curtailment terms. Cost units are
not documented by the source data, so values below are objective units, not a
claimed currency.

## Results

The higher-budget run used population 24, 80 iterations, and seeds 42101–42103
for each metaheuristic (1,944 candidate evaluations per seed). CBC reported
the MILP solution optimal.

| Method | Seed | Objective | Gap vs. MILP | Runtime (s) | Throughput (kWh) | Terminal SOC (%) |
|---|---:|---:|---:|---:|---:|---:|
| MILP | — | 2.689922 | 0.000% | 0.322 | 37.945 | 50.000000 |
| GA | 42101 | 2.737629 | 1.774% | 38.488 | 36.547 | 50.000000 |
| GA | 42102 | 2.756927 | 2.491% | 39.324 | 33.736 | 50.000000 |
| GA | 42103 | 2.721538 | 1.175% | 39.117 | 31.271 | 50.000000 |
| PSO | 42101 | 2.775500 | 3.181% | 51.422 | 28.035 | 49.990013 |
| PSO | 42102 | 2.739816 | 1.855% | 47.044 | 30.564 | 49.990019 |
| PSO | 42103 | 2.730849 | 1.521% | 37.412 | 37.943 | 49.990863 |

Across the three seeds, GA's mean objective was 2.738698 (mean gap 1.813%;
mean runtime 38.98 s); PSO's was 2.748722 (mean gap 2.186%; mean runtime
45.29 s). The best metaheuristic result was GA seed 42103, still 1.175% above
the MILP optimum. The MILP completed in about 0.32 s, over two orders of
magnitude faster than the metaheuristic runs in this small case.

An initial 40-iteration run is preserved separately. Its best GA and PSO gaps
were 4.866% and 1.599%, respectively. Extending to 80 iterations improved the
best GA result to a 1.175% gap, while the best PSO gap changed only from 1.599%
to 1.521%. From iterations 40 to 80, GA's best objective improved by 0.52–1.06%
across seeds; PSO improved by at most 0.08%. These observations describe only
these seeds and this one profile.

All seven saved dispatches (one MILP and three seeds per metaheuristic) passed
the independent physical validation checks, including energy and power
balance, SOC and power bounds, grid limits, mode exclusion, no battery export,
and terminal SOC tolerance. All six metaheuristic schedules met the terminal
target tolerance. Throughput varied, but it is only a cycling proxy and does
not establish battery degradation or lifetime.

## Interpretation and decision

- The MILP is the preferred method for this formulation and horizon: it
  returned the lowest objective and an optimal solver status much faster.
- GA approached the MILP more closely with the larger search budget and beat
  PSO on best and mean objective in this pilot. It did not beat the MILP.
- PSO largely plateaued between 40 and 80 iterations on these seeds. Its
  terminal SOC remained within the configured tolerance, though not exactly
  50%.
- This single synthetic case is insufficient to rank GA and PSO generally or
  to claim either is superior on nonconvex, nonlinear, or larger problems.
  Their potential role is as derivative-free alternatives for formulations
  the MILP cannot represent, not as a replacement for an available exact
  formulation.
- The cost comparison is aligned because all methods use the same profile,
  objective, initial SOC, and terminal target. The unspecified cost units
  limit interpretation beyond relative objective values.

No larger search or multi-scenario algorithm ranking is justified yet. A
future comparison should first state a reason the exact MILP is inadequate,
then use multiple independent profiles, matched constraints and information,
and a predeclared compute budget.

## Reproduction and saved evidence

Run from the repository root with the project's compatible virtual
environment:

```powershell
.\.venv\Scripts\python.exe src\run_optimization_benchmark.py --output-dir results\optimization_algorithm_benchmark_80iter --population-size 24 --iterations 80
```

The runner refuses to overwrite a non-empty output directory. The initial
default-budget run is in `results/optimization_algorithm_benchmark/`; the
higher-budget run is in `results/optimization_algorithm_benchmark_80iter/`.
Each directory contains a run manifest, summary, convergence history,
independent validation table, and dispatch files. These result directories
are excluded by the root `.gitignore`; retain or archive them separately if
they must be transferred.

The saved input hash, source hashes, software versions, optimizer settings,
and full-horizon information assumption are recorded in each
`run_manifest.json`. Because the follow-up run used full-horizon actual
values, it must not be interpreted as a deployable forecast-aware policy.
