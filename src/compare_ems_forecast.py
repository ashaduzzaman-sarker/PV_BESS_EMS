
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS, optimize_ems
from forecast_aware_rule_based_ems import run_forecast_aware_ems


BASE_DIR = Path(__file__).resolve().parents[1]
FORECAST_DIR = BASE_DIR / "data" / "forecasts"
RESULT_DIR = BASE_DIR / "results" / "forecast_study_v1"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


def objective_cost(results, actual, p):
    dt = p["time_step_hours"]

    purchase = (
        actual["buy_price"].to_numpy()
        * results["grid_import_kw"].to_numpy()
    ).sum() * dt

    revenue = (
        actual["sell_price"].to_numpy()
        * results["grid_export_kw"].to_numpy()
    ).sum() * dt

    throughput = (
        results["charge_kw"].to_numpy()
        + results["discharge_kw"].to_numpy()
    ).sum() * p["battery_throughput_cost"] * dt

    curtailment = (
        results["curtailment_kw"].sum()
        * p["curtailment_cost"] * dt
    )

    return purchase - revenue + throughput + curtailment


def validate_results(results, actual, p):
    required = [
        "hour", "pv_kw", "load_kw",
        "pv_used_kw", "curtailment_kw",
        "charge_kw", "discharge_kw",
        "grid_import_kw", "grid_export_kw",
        "soc_start_pct", "soc_end_pct",
        "power_balance_residual_kw",
        "pv_allocation_residual_kw",
        "battery_energy_residual_kwh",
    ]

    missing = [c for c in required if c not in results.columns]
    if missing:
        raise ValueError(f"Controller output missing: {missing}")

    if len(results) != len(actual):
        raise ValueError("Controller output row count mismatch.")

    for col in ["hour", "pv_kw", "load_kw"]:
        if not np.allclose(
            results[col].to_numpy(dtype=float),
            actual[col].to_numpy(dtype=float),
        ):
            raise ValueError(f"Output mismatch in {col}.")

    numeric = results.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite controller output detected.")

    dt = p["time_step_hours"]
    capacity = p["battery_capacity_kwh"]

    if results["charge_kw"].max() > p["max_charge_kw"] + 1e-6:
        raise ValueError("Battery charge power limit exceeded.")

    if results["discharge_kw"].max() > p["max_discharge_kw"] + 1e-6:
        raise ValueError("Battery discharge power limit exceeded.")

    if results["grid_import_kw"].max() > p["grid_import_limit_kw"] + 1e-6:
        raise ValueError("Grid import limit exceeded.")

    if results["grid_export_kw"].max() > p["grid_export_limit_kw"] + 1e-6:
        raise ValueError("Grid export limit exceeded.")

    if (
        results["charge_kw"].to_numpy()
        * results["discharge_kw"].to_numpy()
    ).max() > 1e-8:
        raise ValueError("Simultaneous battery charge/discharge detected.")

    if (
        results["grid_import_kw"].to_numpy()
        * results["grid_export_kw"].to_numpy()
    ).max() > 1e-8:
        raise ValueError("Simultaneous grid import/export detected.")

    if (results["battery_export_kw"].abs() > 1e-8).any():
        raise ValueError("Battery-to-grid export detected.")

    soc = np.r_[
        p["initial_soc"] * 100,
        results["soc_end_pct"].to_numpy(dtype=float)
    ]

    if soc.min() < p["minimum_soc"] * 100 - 1e-6:
        raise ValueError("Minimum SOC violated.")

    if soc.max() > p["maximum_soc"] * 100 + 1e-6:
        raise ValueError("Maximum SOC violated.")

    errors = {
        "power_balance": results["power_balance_residual_kw"].abs().max(),
        "pv_allocation": results["pv_allocation_residual_kw"].abs().max(),
        "battery_energy": results["battery_energy_residual_kwh"].abs().max(),
    }

    if max(errors.values()) > 1e-5:
        raise ValueError(f"Residual validation failed: {errors}")

    return errors


def run_one_case(case_name):
    forecast_file = FORECAST_DIR / f"forecast_{case_name}.csv"

    if not forecast_file.exists():
        raise FileNotFoundError(f"Missing forecast file: {forecast_file}")

    df = pd.read_csv(forecast_file)

    start = perf_counter()
    results, summary = run_forecast_aware_ems(df.copy(), PARAMS)
    runtime = perf_counter() - start

    errors = validate_results(results, df, PARAMS)

    # Evaluate using realised values, never forecast values.
    cost = objective_cost(results, df, PARAMS)

    results.to_csv(
        RESULT_DIR / f"forecast_aware_{case_name}_results.csv",
        index=False,
    )

    target_soc = PARAMS["terminal_soc"] * 100
    terminal_soc = float(results["soc_end_pct"].iloc[-1])

    metrics = {
        "forecast_case": case_name,
        "controller": "Forecast-aware rule-based",
        "objective_cost": cost,
        "execution_time_seconds": runtime,
        "grid_import_kwh": results["grid_import_kw"].sum()
            * PARAMS["time_step_hours"],
        "grid_export_kwh": results["grid_export_kw"].sum()
            * PARAMS["time_step_hours"],
        "battery_charge_kwh": results["charge_kw"].sum()
            * PARAMS["time_step_hours"],
        "battery_discharge_kwh": results["discharge_kw"].sum()
            * PARAMS["time_step_hours"],
        "battery_throughput_kwh": (
            results["charge_kw"].sum()
            + results["discharge_kw"].sum()
        ) * PARAMS["time_step_hours"],
        "pv_curtailment_kwh": results["curtailment_kw"].sum()
            * PARAMS["time_step_hours"],
        "minimum_soc_pct": min(
            PARAMS["initial_soc"] * 100,
            results["soc_end_pct"].min()
        ),
        "maximum_soc_pct": max(
            PARAMS["initial_soc"] * 100,
            results["soc_end_pct"].max()
        ),
        "terminal_soc_pct": terminal_soc,
        "terminal_soc_deviation_pp": abs(terminal_soc - target_soc),
        "terminal_soc_met": abs(terminal_soc - target_soc) <= 0.01,
        "maximum_power_balance_error_kw": errors["power_balance"],
        "maximum_pv_allocation_error_kw": errors["pv_allocation"],
        "maximum_battery_energy_error_kwh": errors["battery_energy"],
        "forecast_data_status": "SYNTHETIC_EXPERIMENTAL",
    }

    print(f"\nForecast case: {case_name}")
    print(f"Objective cost: ${cost:.6f}")
    print(f"Terminal SOC: {terminal_soc:.4f}%")
    print(f"Terminal target met: {metrics['terminal_soc_met']}")
    print(f"Maximum power residual: {errors['power_balance']:.3e} kW")
    print(f"Maximum PV residual: {errors['pv_allocation']:.3e} kW")
    print(f"Maximum battery residual: {errors['battery_energy']:.3e} kWh")

    return metrics


def main():
    print("=" * 75)
    print("STAGE 4.12 — FORECAST-AWARE EMS EXPERIMENT")
    print("=" * 75)

    rows = []

    for case in ["perfect", "moderate", "severe"]:
        rows.append(run_one_case(case))

    comparison = pd.DataFrame(rows)

    output_file = RESULT_DIR / "forecast_aware_comparison_v1.csv"
    comparison.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("FORECAST-AWARE CONTROLLER RESULTS")
    print("=" * 75)

    columns = [
        "forecast_case",
        "objective_cost",
        "grid_import_kwh",
        "grid_export_kwh",
        "battery_throughput_kwh",
        "terminal_soc_pct",
        "terminal_soc_met",
        "maximum_power_balance_error_kw",
        "maximum_pv_allocation_error_kw",
        "maximum_battery_energy_error_kwh",
    ]

    print(comparison[columns].to_string(index=False))
    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()
