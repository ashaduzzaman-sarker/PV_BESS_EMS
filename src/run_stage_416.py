
from pathlib import Path
import time
import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "forecasts"
    / "stage_415" / "multiday_7day_forecast.csv"
)

OUTPUT_DIR = ROOT / "results" / "stage_416"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Keep the Stage 4.15 MPC configuration unchanged.
HORIZON = 12
TERMINAL_PENALTY = 0.25
TOL = 1e-5

# Controlled experiment: change only the minimum SOC.
MINIMUM_SOC_CASES = [0.20, 0.30, 0.40]

REQUIRED_INPUTS = [
    "hour",
    "day",
    "hour_of_day",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
]

REQUIRED_OUTPUTS = [
    "charge_kw",
    "discharge_kw",
    "grid_import_kw",
    "grid_export_kw",
    "curtailment_kw",
    "soc_start_pct",
    "soc_end_pct",
    "power_balance_residual_kw",
    "pv_allocation_residual_kw",
    "battery_energy_residual_kwh",
]


def max_abs(values):
    return float(
        np.max(np.abs(np.asarray(values, dtype=float)))
    )


def validate_results(df, result, params):

    errors = []

    missing = [
        col for col in REQUIRED_OUTPUTS
        if col not in result.columns
    ]

    if missing:
        return [f"Missing output columns: {missing}"]

    if len(df) != 168 or len(result) != 168:
        return ["Expected 168 input and output rows"]

    numeric = result[REQUIRED_OUTPUTS].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        errors.append("Non-finite MPC output values")

    # SOC bounds for this experiment.
    soc_start = result["soc_start_pct"].to_numpy(dtype=float)
    soc_end = result["soc_end_pct"].to_numpy(dtype=float)

    soc = np.concatenate([soc_start, soc_end])

    min_soc = params["minimum_soc"] * 100
    max_soc = params["maximum_soc"] * 100

    if soc.min() < min_soc - TOL:
        errors.append("Minimum SOC violation")

    if soc.max() > max_soc + TOL:
        errors.append("Maximum SOC violation")

    # Initial SOC.
    initial_soc = params["initial_soc"] * 100

    if abs(soc_start[0] - initial_soc) > 0.01:
        errors.append("Initial SOC mismatch")

    # Continuous SOC, including day boundaries.
    continuity_error = max_abs(
        soc_start[1:] - soc_end[:-1]
    )

    if continuity_error > 0.01:
        errors.append(
            f"SOC continuity violation: {continuity_error:.8f}%"
        )

    # Battery power limits and nonnegative dispatch.
    if result["charge_kw"].min() < -TOL:
        errors.append("Negative battery charging power")

    if result["discharge_kw"].min() < -TOL:
        errors.append("Negative battery discharging power")

    if result["charge_kw"].max() > params["max_charge_kw"] + TOL:
        errors.append("Battery charging limit exceeded")

    if result["discharge_kw"].max() > params["max_discharge_kw"] + TOL:
        errors.append("Battery discharging limit exceeded")

    # Grid limits.
    if result["grid_import_kw"].min() < -TOL:
        errors.append("Negative grid import")

    if result["grid_export_kw"].min() < -TOL:
        errors.append("Negative grid export")

    if (
        result["grid_import_kw"].max()
        > params["grid_import_limit_kw"] + TOL
    ):
        errors.append("Grid import limit exceeded")

    if (
        result["grid_export_kw"].max()
        > params["grid_export_limit_kw"] + TOL
    ):
        errors.append("Grid export limit exceeded")

    # No simultaneous battery charging/discharging.
    simultaneous_battery = (
        (result["charge_kw"] > TOL)
        & (result["discharge_kw"] > TOL)
    )

    if simultaneous_battery.any():
        errors.append("Simultaneous battery charging/discharging")

    # No simultaneous grid import/export.
    simultaneous_grid = (
        (result["grid_import_kw"] > TOL)
        & (result["grid_export_kw"] > TOL)
    )

    if simultaneous_grid.any():
        errors.append("Simultaneous grid import/export")

    # Battery-to-grid export must remain zero.
    for col in ["battery_to_grid_kw", "battery_export_kw"]:
        if col in result.columns:
            if max_abs(result[col]) > TOL:
                errors.append("Battery-to-grid export detected")

    # Energy and power balance residuals.
    residuals = {
        "power balance": "power_balance_residual_kw",
        "PV allocation": "pv_allocation_residual_kw",
        "battery energy": "battery_energy_residual_kwh",
    }

    for label, column in residuals.items():
        if max_abs(result[column]) > TOL:
            errors.append(f"{label} residual exceeds tolerance")

    # One terminal SOC target at the end of the seven-day period.
    terminal_soc = float(soc_end[-1])
    target_soc = params["terminal_soc"] * 100

    if abs(terminal_soc - target_soc) > 0.01:
        errors.append(
            f"Final SOC target not met: {terminal_soc:.6f}%"
        )

    return errors


def calculate_cost_components(df, result, params):

    dt = params["time_step_hours"]

    grid_import = result["grid_import_kw"].to_numpy(dtype=float)
    grid_export = result["grid_export_kw"].to_numpy(dtype=float)
    charge = result["charge_kw"].to_numpy(dtype=float)
    discharge = result["discharge_kw"].to_numpy(dtype=float)
    curtailment = result["curtailment_kw"].to_numpy(dtype=float)

    actual_buy = df["buy_price"].to_numpy(dtype=float)
    actual_sell = df["sell_price"].to_numpy(dtype=float)

    purchase_cost = grid_import * actual_buy * dt
    export_revenue = grid_export * actual_sell * dt

    throughput = (charge + discharge) * dt
    curtailment_energy = curtailment * dt

    throughput_cost = (
        throughput * params["battery_throughput_cost"]
    )

    curtailment_cost = (
        curtailment_energy * params["curtailment_cost"]
    )

    hourly_cost = (
        purchase_cost
        - export_revenue
        + throughput_cost
        + curtailment_cost
    )

    return pd.DataFrame({
        "day": df["day"].to_numpy(),
        "hour": df["hour"].to_numpy(),
        "purchase_cost": purchase_cost,
        "export_revenue": export_revenue,
        "throughput_cost": throughput_cost,
        "curtailment_cost": curtailment_cost,
        "realized_operating_cost": hourly_cost,
        "grid_import_kwh": grid_import * dt,
        "grid_export_kwh": grid_export * dt,
        "battery_throughput_kwh": throughput,
        "curtailment_kwh": curtailment_energy,
    })


def run_case(df, minimum_soc):

    # Copy the baseline parameters; never modify global PARAMS.
    params = dict(PARAMS)
    params["minimum_soc"] = minimum_soc

    case_name = f"minimum_soc_{int(minimum_soc * 100)}"
    case_dir = OUTPUT_DIR / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    print("\n--------------------------------------")
    print(f"Running {case_name}")
    print("--------------------------------------")
    print(f"Minimum SOC: {minimum_soc * 100:.1f}%")
    print(f"Initial SOC: {params['initial_soc'] * 100:.1f}%")
    print(f"Terminal SOC: {params['terminal_soc'] * 100:.1f}%")

    start = time.perf_counter()

    result, optimizer_summary = run_mpc_ems(
        df,
        params,
        horizon=HORIZON,
        terminal_penalty=TERMINAL_PENALTY,
    )

    runtime = time.perf_counter() - start

    if len(result) != len(df):
        raise RuntimeError(
            f"{case_name}: MPC output length differs from input"
        )

    errors = validate_results(df, result, params)

    # Attach time and forecast information.
    dispatch = result.copy()

    dispatch["hour"] = df["hour"].to_numpy()
    dispatch["day"] = df["day"].to_numpy()
    dispatch["hour_of_day"] = df["hour_of_day"].to_numpy()

    dispatch["actual_buy_price"] = df["buy_price"].to_numpy()
    dispatch["actual_sell_price"] = df["sell_price"].to_numpy()

    dispatch["buy_price_forecast"] = (
        df["buy_price_forecast"].to_numpy()
    )

    dispatch["sell_price_forecast"] = (
        df["sell_price_forecast"].to_numpy()
    )

    dispatch["minimum_soc_setting_pct"] = minimum_soc * 100

    dispatch_path = case_dir / "dispatch.csv"
    dispatch.to_csv(dispatch_path, index=False)

    # Calculate realized cost using actual tariffs.
    cost_data = calculate_cost_components(
        df,
        result,
        params,
    )

    cost_path = case_dir / "hourly_cost.csv"
    cost_data.to_csv(cost_path, index=False)

    # Daily operational summary.
    daily = (
        cost_data.groupby("day")
        .agg(
            purchase_cost=("purchase_cost", "sum"),
            export_revenue=("export_revenue", "sum"),
            throughput_cost=("throughput_cost", "sum"),
            curtailment_cost=("curtailment_cost", "sum"),
            realized_operating_cost=(
                "realized_operating_cost", "sum"
            ),
            grid_import_kwh=("grid_import_kwh", "sum"),
            grid_export_kwh=("grid_export_kwh", "sum"),
            battery_throughput_kwh=(
                "battery_throughput_kwh", "sum"
            ),
            curtailment_kwh=("curtailment_kwh", "sum"),
        )
        .reset_index()
    )

    daily["soc_start_pct"] = [
        result["soc_start_pct"].iloc[(day - 1) * 24]
        for day in range(1, 8)
    ]

    daily["soc_end_pct"] = [
        result["soc_end_pct"].iloc[day * 24 - 1]
        for day in range(1, 8)
    ]

    daily["hours_at_minimum_soc"] = [
        int(
            (
                result["soc_end_pct"].iloc[
                    (day - 1) * 24:day * 24
                ]
                <= minimum_soc * 100 + 0.01
            ).sum()
        )
        for day in range(1, 8)
    ]

    daily_path = case_dir / "daily_summary.csv"
    daily.to_csv(daily_path, index=False)

    # Overall experiment summary.
    total_cost = float(
        cost_data["realized_operating_cost"].sum()
    )

    summary = {
        "case": case_name,
        "minimum_soc_setting_pct": minimum_soc * 100,
        "data_status": "SYNTHETIC_EXPERIMENTAL",
        "time_steps": len(df),
        "days": int(df["day"].nunique()),
        "horizon_hours": HORIZON,
        "terminal_penalty": TERMINAL_PENALTY,
        "runtime_seconds": runtime,
        "initial_soc_pct": float(
            result["soc_start_pct"].iloc[0]
        ),
        "final_soc_pct": float(
            result["soc_end_pct"].iloc[-1]
        ),
        "realized_operating_cost": total_cost,
        "grid_import_kwh": float(
            cost_data["grid_import_kwh"].sum()
        ),
        "grid_export_kwh": float(
            cost_data["grid_export_kwh"].sum()
        ),
        "battery_throughput_kwh": float(
            cost_data["battery_throughput_kwh"].sum()
        ),
        "curtailment_kwh": float(
            cost_data["curtailment_kwh"].sum()
        ),
        "minimum_observed_soc_pct": float(
            min(
                result["soc_start_pct"].min(),
                result["soc_end_pct"].min(),
            )
        ),
        "maximum_observed_soc_pct": float(
            max(
                result["soc_start_pct"].max(),
                result["soc_end_pct"].max(),
            )
        ),
        "hours_at_minimum_soc": int(
            (
                result["soc_end_pct"]
                <= minimum_soc * 100 + 0.01
            ).sum()
        ),
        "max_power_balance_residual_kw": max_abs(
            result["power_balance_residual_kw"]
        ),
        "max_pv_allocation_residual_kw": max_abs(
            result["pv_allocation_residual_kw"]
        ),
        "max_battery_energy_residual_kwh": max_abs(
            result["battery_energy_residual_kwh"]
        ),
        "validation_pass": len(errors) == 0,
        "validation_errors": "; ".join(errors),
    }

    summary_path = case_dir / "summary.csv"

    pd.DataFrame([summary]).to_csv(
        summary_path,
        index=False,
    )

    print(f"Runtime: {runtime:.3f} seconds")
    print(f"Realized operating cost: ${total_cost:.6f}")
    print(
        f"Grid import: {summary['grid_import_kwh']:.4f} kWh"
    )
    print(
        f"Grid export: {summary['grid_export_kwh']:.4f} kWh"
    )
    print(
        f"Battery throughput: "
        f"{summary['battery_throughput_kwh']:.4f} kWh"
    )
    print(
        f"Observed SOC range: "
        f"{summary['minimum_observed_soc_pct']:.3f}% - "
        f"{summary['maximum_observed_soc_pct']:.3f}%"
    )
    print(
        f"Hours ending at configured minimum SOC: "
        f"{summary['hours_at_minimum_soc']}"
    )

    if errors:
        print("\nVALIDATION FAILED:")
        for error in errors:
            print("-", error)
    else:
        print("VALIDATION PASSED")

    print(f"Saved case results: {case_dir}")

    if errors:
        raise RuntimeError(
            f"{case_name} validation failed. "
            "Stop and investigate before comparing results."
        )

    return summary


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing = [
        col for col in REQUIRED_INPUTS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    for col in REQUIRED_INPUTS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not np.isfinite(
        df[REQUIRED_INPUTS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite input values detected")

    if len(df) != 168:
        raise ValueError(
            f"Expected 168 records, found {len(df)}"
        )

    print("\n======================================")
    print("STAGE 4.16 — BATTERY RESERVE SENSITIVITY")
    print("======================================")
    print(f"Input: {INPUT_FILE}")
    print(f"Time steps: {len(df)}")
    print(f"MPC horizon: {HORIZON} hours")
    print(f"Terminal penalty: {TERMINAL_PENALTY}")
    print(f"Minimum SOC cases: {MINIMUM_SOC_CASES}")

    summaries = []

    for minimum_soc in MINIMUM_SOC_CASES:
        summary = run_case(df, minimum_soc)
        summaries.append(summary)

    comparison = pd.DataFrame(summaries)

    comparison_path = OUTPUT_DIR / "reserve_sensitivity_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\n======================================")
    print("STAGE 4.16 COMPARISON")
    print("======================================")

    display_columns = [
        "minimum_soc_setting_pct",
        "realized_operating_cost",
        "grid_import_kwh",
        "grid_export_kwh",
        "battery_throughput_kwh",
        "hours_at_minimum_soc",
        "runtime_seconds",
        "validation_pass",
    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Compare the 20% rerun with the saved Stage 4.15 baseline.
    baseline_path = (
        ROOT / "results" / "stage_415"
        / "seven_day_mpc_summary.csv"
    )

    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path).iloc[0]
        rerun = comparison.iloc[0]

        print("\n20% baseline reproducibility check:")

        for metric in [
            "realized_operating_cost",
            "grid_import_kwh",
            "grid_export_kwh",
            "battery_throughput_kwh",
        ]:
            old_value = float(baseline[metric])
            new_value = float(rerun[metric])

            print(
                f"{metric}: "
                f"Stage 4.15 = {old_value:.6f}, "
                f"Stage 4.16 rerun = {new_value:.6f}, "
                f"difference = {new_value - old_value:+.6f}"
            )

    print("\nSaved comparison:")
    print(comparison_path)

    print("\nSTAGE 4.16 EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
