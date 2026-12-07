"""Compare MILP, a genetic algorithm, and PSO on one paired 24-hour case."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from battery_environment import BatteryEnvironment, BatterySystemConfig
from ems_optimizer import PARAMS, optimize_ems
from metaheuristic_optimizers import (
    genetic_search,
    particle_swarm_search,
)


INPUT_PATH = ROOT / "data" / "forecasts" / "stage_418" / "scenario_01" / "moderate.csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "optimization_algorithm_benchmark"
HORIZON = 24
TERMINAL_TOLERANCE_PP = 0.01
DEFAULT_SEEDS = (42101, 42102, 42103)
DEFAULT_POPULATION_SIZE = 24
DEFAULT_ITERATIONS = 40
PHYSICAL_TOLERANCE = 1e-5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Value is not JSON serializable: {type(value).__name__}")


def _load_case() -> tuple[pd.DataFrame, BatterySystemConfig]:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing benchmark input: {INPUT_PATH}")
    full_data = pd.read_csv(INPUT_PATH)
    if len(full_data) < HORIZON:
        raise ValueError(f"Expected at least {HORIZON} hourly rows")
    data = full_data.iloc[:HORIZON].copy().reset_index(drop=True)
    expected_hours = np.arange(HORIZON, dtype=float)
    if not np.array_equal(
        pd.to_numeric(data["hour"], errors="raise").to_numpy(dtype=float),
        expected_hours,
    ):
        raise ValueError("Selected input must contain hours 0 through 23")

    p = PARAMS.copy()
    config = BatterySystemConfig(
        battery_capacity_kwh=float(p["battery_capacity_kwh"]),
        initial_soc=float(p["initial_soc"]),
        minimum_soc=float(p["minimum_soc"]),
        maximum_soc=float(p["maximum_soc"]),
        terminal_soc=float(p["terminal_soc"]),
        max_charge_kw=float(p["max_charge_kw"]),
        max_discharge_kw=float(p["max_discharge_kw"]),
        charge_efficiency=float(p["charge_efficiency"]),
        discharge_efficiency=float(p["discharge_efficiency"]),
        grid_import_limit_kw=float(p["grid_import_limit_kw"]),
        grid_export_limit_kw=float(p["grid_export_limit_kw"]),
        time_step_hours=float(p["time_step_hours"]),
        battery_throughput_cost=float(p["battery_throughput_cost"]),
        curtailment_cost=float(p["curtailment_cost"]),
        terminal_soc_tolerance_pp=TERMINAL_TOLERANCE_PP,
    )
    return data, config


def _validate_dispatch(
    dispatch: pd.DataFrame,
    data: pd.DataFrame,
    config: BatterySystemConfig,
) -> dict[str, bool]:
    required = (
        "hour",
        "pv_kw",
        "load_kw",
        "pv_to_load_kw",
        "pv_charge_kw",
        "pv_export_kw",
        "curtailment_kw",
        "grid_to_load_kw",
        "grid_charge_kw",
        "battery_to_load_kw",
        "charge_kw",
        "discharge_kw",
        "grid_import_kw",
        "grid_export_kw",
        "battery_export_kw",
        "soc_start_pct",
        "soc_end_pct",
        "battery_energy_start_kwh",
        "battery_energy_end_kwh",
    )
    if any(column not in dispatch.columns for column in required):
        return {"required_columns": False, "all_checks": False}
    if len(dispatch) != len(data):
        return {"row_count": False, "all_checks": False}

    values = dispatch.loc[:, required].to_numpy(dtype=float)
    dt = config.time_step_hours
    capacity = config.battery_capacity_kwh
    checks = {
        "numeric_finite": bool(np.isfinite(values).all()),
        "hour_alignment": bool(np.allclose(
            dispatch["hour"], data["hour"], atol=PHYSICAL_TOLERANCE, rtol=0
        )),
        "initial_soc": abs(
            float(dispatch["soc_start_pct"].iloc[0]) - 100 * config.initial_soc
        ) <= PHYSICAL_TOLERANCE,
        "soc_continuity": bool(np.allclose(
            dispatch["soc_start_pct"].to_numpy(dtype=float)[1:],
            dispatch["soc_end_pct"].to_numpy(dtype=float)[:-1],
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
        "soc_bounds": bool(
            dispatch["soc_start_pct"].min() >= 100 * config.minimum_soc - PHYSICAL_TOLERANCE
            and dispatch["soc_end_pct"].min() >= 100 * config.minimum_soc - PHYSICAL_TOLERANCE
            and dispatch["soc_start_pct"].max() <= 100 * config.maximum_soc + PHYSICAL_TOLERANCE
            and dispatch["soc_end_pct"].max() <= 100 * config.maximum_soc + PHYSICAL_TOLERANCE
        ),
        "power_limits": bool(
            dispatch["charge_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["discharge_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["charge_kw"].max() <= config.max_charge_kw + PHYSICAL_TOLERANCE
            and dispatch["discharge_kw"].max() <= config.max_discharge_kw + PHYSICAL_TOLERANCE
        ),
        "grid_limits": bool(
            dispatch["grid_import_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["grid_export_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["grid_import_kw"].max() <= config.grid_import_limit_kw + PHYSICAL_TOLERANCE
            and dispatch["grid_export_kw"].max() <= config.grid_export_limit_kw + PHYSICAL_TOLERANCE
        ),
        "nonnegative_flows": bool(
            (dispatch[list(required[3:15])] >= -PHYSICAL_TOLERANCE).all().all()
        ),
        "no_simultaneous_battery_modes": not bool((
            (dispatch["charge_kw"] > PHYSICAL_TOLERANCE)
            & (dispatch["discharge_kw"] > PHYSICAL_TOLERANCE)
        ).any()),
        "no_simultaneous_grid_modes": not bool((
            (dispatch["grid_import_kw"] > PHYSICAL_TOLERANCE)
            & (dispatch["grid_export_kw"] > PHYSICAL_TOLERANCE)
        ).any()),
        "no_battery_export": bool(
            dispatch["battery_export_kw"].abs().max() <= PHYSICAL_TOLERANCE
        ),
        "pv_allocation": bool(np.allclose(
            dispatch["pv_to_load_kw"]
            + dispatch["pv_charge_kw"]
            + dispatch["pv_export_kw"]
            + dispatch["curtailment_kw"],
            data["pv_kw"],
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
        "load_balance": bool(np.allclose(
            dispatch["pv_to_load_kw"]
            + dispatch["battery_to_load_kw"]
            + dispatch["grid_to_load_kw"],
            data["load_kw"],
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
        "battery_energy_balance": bool(np.allclose(
            dispatch["battery_energy_end_kwh"]
            - dispatch["battery_energy_start_kwh"],
            dt * (
                config.charge_efficiency * dispatch["charge_kw"]
                - dispatch["discharge_kw"] / config.discharge_efficiency
            ),
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
        "aggregate_power_balance": bool(np.allclose(
            data["pv_kw"]
            + dispatch["grid_import_kw"]
            + dispatch["discharge_kw"],
            data["load_kw"]
            + dispatch["charge_kw"]
            + dispatch["grid_export_kw"]
            + dispatch["curtailment_kw"],
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
        "terminal_soc": abs(
            float(dispatch["soc_end_pct"].iloc[-1]) - 100 * config.terminal_soc
        ) <= config.terminal_soc_tolerance_pp,
        "energy_soc_consistency": bool(np.allclose(
            dispatch["battery_energy_end_kwh"],
            dispatch["soc_end_pct"] * capacity / 100,
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        )),
    }
    checks["all_checks"] = all(checks.values())
    return checks


def _dispatch_from_actions(
    data: pd.DataFrame,
    config: BatterySystemConfig,
    actions_kw: tuple[float, ...],
) -> pd.DataFrame:
    if len(actions_kw) != len(data):
        raise ValueError("Action schedule length does not match the input horizon")
    env = BatteryEnvironment(
        data,
        config=config,
        forecast_horizon=12,
        terminal_soc_penalty_per_kwh=0.0,
    )
    env.reset()
    rows = []
    for index, action in enumerate(actions_kw):
        _, _, _, _, info = env.step(action)
        source = data.iloc[index]
        rows.append({
            "hour": float(source["hour"]),
            "pv_kw": float(source["pv_kw"]),
            "load_kw": float(source["load_kw"]),
            "buy_price": float(source["buy_price"]),
            "sell_price": float(source["sell_price"]),
            "requested_action_kw": float(action),
            "executed_action_kw": info["executed_action_kw"],
            "pv_to_load_kw": info["pv_to_load_kw"],
            "pv_charge_kw": info["pv_to_charge_kw"],
            "pv_export_kw": info["grid_export_kw"],
            "curtailment_kw": info["curtailment_kw"],
            "grid_to_load_kw": info["grid_to_load_kw"],
            "grid_charge_kw": info["grid_to_charge_kw"],
            "battery_to_load_kw": info["battery_to_load_kw"],
            "charge_kw": info["charge_kw"],
            "discharge_kw": info["discharge_kw"],
            "grid_import_kw": info["grid_import_kw"],
            "grid_export_kw": info["grid_export_kw"],
            "battery_export_kw": info["battery_export_kw"],
            "soc_start_pct": info["soc_start_pct"],
            "soc_end_pct": info["soc_end_pct"],
            "battery_energy_start_kwh": info["energy_start_kwh"],
            "battery_energy_end_kwh": info["energy_end_kwh"],
            "power_balance_residual_kw": info["power_balance_residual_kw"],
            "pv_allocation_residual_kw": info["pv_allocation_residual_kw"],
            "battery_energy_residual_kwh": info["battery_energy_residual_kwh"],
            "battery_throughput_kwh": info["battery_throughput_kwh"],
            "operating_cost": info["operating_cost"],
        })
    return pd.DataFrame(rows)


def _metrics(
    method: str,
    seed: Optional[int],
    dispatch: pd.DataFrame,
    config: BatterySystemConfig,
    runtime_seconds: float,
    evaluation_count: int,
    solver_status: str,
    feasible: bool,
    failure_reason: Optional[str] = None,
) -> dict[str, Any]:
    cost = float(dispatch["operating_cost"].sum())
    soc = np.concatenate([
        dispatch["soc_start_pct"].to_numpy(dtype=float),
        dispatch["soc_end_pct"].to_numpy(dtype=float),
    ])
    return {
        "method": method,
        "seed": seed,
        "status": solver_status,
        "feasible": bool(feasible),
        "failure_reason": failure_reason,
        "runtime_seconds": float(runtime_seconds),
        "evaluations": int(evaluation_count),
        "objective_cost": cost,
        "cost_gap_vs_milp_pct": np.nan,
        "grid_import_kwh": float(dispatch["grid_import_kw"].sum() * config.time_step_hours),
        "grid_export_kwh": float(dispatch["grid_export_kw"].sum() * config.time_step_hours),
        "battery_charge_kwh": float(dispatch["charge_kw"].sum() * config.time_step_hours),
        "battery_discharge_kwh": float(dispatch["discharge_kw"].sum() * config.time_step_hours),
        "battery_throughput_kwh": float(
            (dispatch["charge_kw"].sum() + dispatch["discharge_kw"].sum())
            * config.time_step_hours
        ),
        "minimum_soc_pct": float(soc.min()),
        "maximum_soc_pct": float(soc.max()),
        "terminal_soc_pct": float(dispatch["soc_end_pct"].iloc[-1]),
        "terminal_soc_deviation_pp": abs(
            float(dispatch["soc_end_pct"].iloc[-1]) - 100 * config.terminal_soc
        ),
    }


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_jsonable) + "\n",
        encoding="utf-8",
    )


def run_benchmark(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    population_size: int = DEFAULT_POPULATION_SIZE,
    iterations: int = DEFAULT_ITERATIONS,
) -> pd.DataFrame:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark outputs: {output_dir}"
        )
    data, config = _load_case()
    params = PARAMS.copy()

    summary_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    dispatch_outputs: dict[str, pd.DataFrame] = {}

    milp_start = time.perf_counter()
    milp_dispatch, milp_summary = optimize_ems(data, params)
    milp_runtime = time.perf_counter() - milp_start
    milp_checks = _validate_dispatch(milp_dispatch, data, config)
    if not milp_checks["all_checks"]:
        raise AssertionError(f"MILP failed independent validation: {milp_checks}")
    milp_cost = float(milp_summary["objective_cost"])
    milp_dispatch = milp_dispatch.copy()
    milp_dispatch["operating_cost"] = (
        config.time_step_hours
        * (
            data["buy_price"] * milp_dispatch["grid_import_kw"]
            - data["sell_price"] * milp_dispatch["grid_export_kw"]
            + config.battery_throughput_cost
            * (milp_dispatch["charge_kw"] + milp_dispatch["discharge_kw"])
            + config.curtailment_cost * milp_dispatch["curtailment_kw"]
        )
    )
    milp_metrics = _metrics(
        "MILP",
        None,
        milp_dispatch,
        config,
        milp_runtime,
        1,
        str(milp_summary["solver_status"]),
        True,
    )
    milp_metrics["objective_cost"] = milp_cost
    milp_metrics["cost_gap_vs_milp_pct"] = 0.0
    summary_rows.append(milp_metrics)
    validation_rows.append({"method": "MILP", "seed": None, **milp_checks})
    dispatch_outputs["milp"] = milp_dispatch

    searches = (
        ("GA", genetic_search),
        ("PSO", particle_swarm_search),
    )
    for method, search in searches:
        for seed in seeds:
            start = time.perf_counter()
            best, history, evaluations = search(
                data,
                config,
                seed=seed,
                population_size=population_size,
                **({"generations": iterations} if method == "GA" else {"iterations": iterations}),
            )
            runtime = time.perf_counter() - start
            for record in history:
                convergence_rows.append({
                    "method": method,
                    "seed": seed,
                    **record,
                })

            if best.feasible:
                dispatch = _dispatch_from_actions(data, config, best.actions_kw)
                checks = _validate_dispatch(dispatch, data, config)
                if not checks["all_checks"]:
                    raise AssertionError(
                        f"{method} seed {seed} failed independent validation: {checks}"
                    )
                dispatch_outputs[f"{method.lower()}_seed_{seed}"] = dispatch
                status = "feasible"
            else:
                dispatch = pd.DataFrame({
                    "hour": data["hour"],
                    "pv_kw": data["pv_kw"],
                    "load_kw": data["load_kw"],
                    "operating_cost": [np.nan] * len(data),
                    "soc_start_pct": [np.nan] * len(data),
                    "soc_end_pct": [np.nan] * len(data),
                    "grid_import_kw": [np.nan] * len(data),
                    "grid_export_kw": [np.nan] * len(data),
                    "charge_kw": [np.nan] * len(data),
                    "discharge_kw": [np.nan] * len(data),
                })
                checks = {"all_checks": False, "candidate_feasible": False}
                status = "no_feasible_candidate"

            if best.feasible:
                metrics = _metrics(
                    method,
                    seed,
                    dispatch,
                    config,
                    runtime,
                    evaluations,
                    status,
                    True,
                    best.failure_reason,
                )
                if best.terminal_deviation_pp is not None:
                    metrics["terminal_soc_deviation_pp"] = best.terminal_deviation_pp
                metrics["objective_cost"] = best.operating_cost
                metrics["cost_gap_vs_milp_pct"] = (
                    100.0 * (best.operating_cost - milp_cost) / abs(milp_cost)
                    if abs(milp_cost) > 1e-12
                    else None
                )
                if best.operating_cost < milp_cost - PHYSICAL_TOLERANCE:
                    raise AssertionError(
                        f"{method} seed {seed} beat the MILP objective beyond tolerance; "
                        "review solver/model equivalence before reporting results"
                    )
            else:
                metrics = {
                    "method": method,
                    "seed": seed,
                    "status": status,
                    "feasible": False,
                    "failure_reason": best.failure_reason,
                    "runtime_seconds": float(runtime),
                    "evaluations": int(evaluations),
                    "objective_cost": np.nan,
                    "cost_gap_vs_milp_pct": np.nan,
                    "grid_import_kwh": np.nan,
                    "grid_export_kwh": np.nan,
                    "battery_charge_kwh": np.nan,
                    "battery_discharge_kwh": np.nan,
                    "battery_throughput_kwh": np.nan,
                    "minimum_soc_pct": np.nan,
                    "maximum_soc_pct": np.nan,
                    "terminal_soc_pct": best.terminal_soc_pct,
                    "terminal_soc_deviation_pp": best.terminal_deviation_pp,
                }

            summary_rows.append(metrics)
            validation_rows.append({"method": method, "seed": seed, **checks})

    summary = pd.DataFrame(summary_rows)
    convergence = pd.DataFrame(convergence_rows)
    validation = pd.DataFrame(validation_rows)

    output_dir.mkdir(parents=True, exist_ok=False)
    dispatch_dir = output_dir / "dispatch"
    dispatch_dir.mkdir()
    for name, dispatch in dispatch_outputs.items():
        dispatch.to_csv(dispatch_dir / f"{name}.csv", index=False)
    summary.to_csv(output_dir / "benchmark_summary.csv", index=False)
    convergence.to_csv(output_dir / "convergence.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)

    source_files = (
        Path(__file__),
        ROOT / "src" / "ems_optimizer.py",
        ROOT / "src" / "battery_environment.py",
        ROOT / "src" / "metaheuristic_optimizers.py",
    )
    manifest = {
        "experiment_id": "optimization_algorithm_benchmark_24h",
        "benchmark_type": "offline full-horizon solver comparison",
        "input_path": str(INPUT_PATH),
        "input_sha256": _sha256(INPUT_PATH),
        "input_rows_used": HORIZON,
        "input_slice": "scenario_01 moderate hours 0-23",
        "input_data_status": (
            str(data["data_status"].iloc[0])
            if "data_status" in data.columns
            else "not specified"
        ),
        "full_horizon_actual_information": True,
        "terminal_soc_is_hard_for_all_methods": True,
        "terminal_soc_tolerance_pp": TERMINAL_TOLERANCE_PP,
        "terminal_action_repair_for_metaheuristics": "last action computed to hit target if physically feasible",
        "config": config.__dict__,
        "metaheuristic_settings": {
            "seeds": seeds,
            "population_size": population_size,
            "iterations": iterations,
            "ga": {
                "encoding": "real-valued signed AC battery power, T-1 optimized actions",
                "selection": "3-way tournament",
                "crossover": "per-gene arithmetic blend",
                "mutation": "annealed Gaussian, per-gene probability max(1/dimension, 0.04)",
                "elitism": max(1, population_size // 12),
                "initial_candidate": "zero-action schedule",
            },
            "pso": {
                "encoding": "real-valued signed AC battery power, T-1 optimized actions",
                "inertia": 0.729,
                "cognitive": 1.49445,
                "social": 1.49445,
                "velocity_limit_fraction_of_range": 0.20,
                "initial_candidate": "zero-action schedule",
            },
            "constraint_handling": (
                "feasibility-first lexicographic fitness; fixed last-step action "
                "repair; environment projection enforces per-step physical limits"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pulp": pulp.__version__,
            "cbc": "PULP_CBC_CMD bundled solver",
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): _sha256(path)
            for path in source_files
        },
        "results_path": str(output_dir),
        "gitignore_note": "results/ is ignored by the repository .gitignore",
    }
    _write_json(manifest, output_dir / "run_manifest.json")

    print(summary.to_string(index=False))
    print(f"\nOutputs saved under: {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="New output directory; existing directories are never overwritten",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--population-size", type=int, default=DEFAULT_POPULATION_SIZE)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args()
    run_benchmark(
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        population_size=args.population_size,
        iterations=args.iterations,
    )


if __name__ == "__main__":
    main()
