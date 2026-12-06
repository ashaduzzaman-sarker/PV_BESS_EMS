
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

OUTPUT_DIR = ROOT / "results" / "stage_415"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 12
TERMINAL_PENALTY = 0.25
TOL = 1e-5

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


def validate_results(df, result):

    errors = []

    missing = [
        col for col in REQUIRED_OUTPUTS
        if col not in result.columns
    ]

    if missing:
        return [f"Missing output columns: {missing}"]

    if len(df) != 168 or len(result) != 168:
        errors.append("Expected 168 input and output rows")
        return errors

    numeric = result[REQUIRED_OUTPUTS].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        errors.append("Non-finite MPC output values")

    # SOC bounds.
    soc = np.concatenate([
        result["soc_start_pct"].to_numpy(dtype=float),
        result["soc_end_pct"].to_numpy(dtype=float),
    ])

    min_soc = PARAMS["minimum_soc"] * 100
    max_soc = PARAMS["maximum_soc"] * 100

    if soc.min() < min_soc - TOL:
        errors.append("Minimum SOC violation")

    if soc.max() > max_soc + TOL:
        errors.append("Maximum SOC violation")

    # Initial SOC.
    initial_soc = PARAMS["initial_soc"] * 100

    if abs(result["soc_start_pct"].iloc[0] - initial_soc) > 0.01:
        errors.append("Initial SOC does not match configured value")

    # SOC continuity across every hourly step, including midnight.
    soc_start = result["soc_start_pct"].to_numpy(dtype=float)
    soc_end = result["soc_end_pct"].to_numpy(dtype=float)

    continuity_error = max_abs(
        soc_start[1:] - soc_end[:-1]
    )

    if continuity_error > 0.01:
        errors.append(
            f"SOC continuity violation: {continuity_error:.8f}%"
        )

    # Battery power limits.
    if result["charge_kw"].max() > PARAMS["max_charge_kw"] + TOL:
        errors.append("Battery charging power limit exceeded")

    if result["discharge_kw"].max() > PARAMS["max_discharge_kw"] + TOL:
        errors.append("Battery discharging power limit exceeded")

    # Grid limits.
    if (
        result["grid_import_kw"].max()
        > PARAMS["grid_import_limit_kw"] + TOL
    ):
        errors.append("Grid import limit exceeded")

    if (
        result["grid_export_kw"].max()
        > PARAMS["grid_export_limit_kw"] + TOL
    ):
        errors.append("Grid export limit exceeded")

    # Simultaneous battery charging/discharging.
    simultaneous_battery = (
        (result["charge_kw"] > TOL)
        & (result["discharge_kw"] > TOL)
    )

    if simultaneous_battery.any():
        errors.append("Simultaneous battery charging/discharging")

    # Simultaneous grid import/export.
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

    # Balance residuals.
    residuals = {
        "power balance": "power_balance_residual_kw",
        "PV allocation": "pv_allocation_residual_kw",
        "battery energy": "battery_energy_residual_kwh",
    }

    for label, column in residuals.items():
        if max_abs(result[column]) > TOL:
            errors.append(f"{label} residual exceeds tolerance")

    # Only one terminal target: the end of the full 7-day period.
    terminal_soc = float(result["soc_end_pct"].iloc[-1])
    target_soc = PARAMS["terminal_soc"] * 100

    if abs(terminal_soc - target_soc) > 0.01:
        errors.append(
            f"Final SOC target not met: {terminal_soc:.6f}%"
        )

    # Confirm there was no artificial daily SOC reset.
    for day in range(2, 8):
        first_index = (day - 1) * 24

        if abs(
            soc_start[first_index] - soc_end[first_index - 1]
        ) > 0.01:
            errors.append(
                f"Battery SOC reset or discontinuity at Day {day}"
            )

    return errors


def calculate_cost_components(df, result):

    dt = PARAMS["time_step_hours"]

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
        throughput * PARAMS["battery_throughput_cost"]
    )

    curtailment_cost = (
        curtailment_energy * PARAMS["curtailment_cost"]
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
            f"Expected 168 hourly records, found {len(df)}"
        )

    print("\n======================================")
    print("STAGE 4.15 — SEVEN-DAY CONTINUOUS MPC")
    print("======================================")

    print(f"Input: {INPUT_FILE}")
    print(f"Time steps: {len(df)}")
    print(f"Horizon: {HORIZON} hours")
    print(f"Terminal penalty: {TERMINAL_PENALTY}")
    print(f"Initial SOC: {PARAMS['initial_soc'] * 100:.2f}%")
    print(f"Final SOC target: {PARAMS['terminal_soc'] * 100:.2f}%")

    start = time.perf_counter()

    result, optimizer_summary = run_mpc_ems(
        df,
        PARAMS,
        horizon=HORIZON,
        terminal_penalty=TERMINAL_PENALTY,
    )

    runtime = time.perf_counter() - start

    errors = validate_results(df, result)

    if len(result) != len(df):
        raise RuntimeError("MPC output length differs from input length")

    # Attach day and hour labels to dispatch output.
    dispatch = result.copy()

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

    dispatch_path = OUTPUT_DIR / "seven_day_mpc_dispatch.csv"
    dispatch.to_csv(dispatch_path, index=False)

    cost_data = calculate_cost_components(df, result)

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

    daily_path = OUTPUT_DIR / "seven_day_daily_summary.csv"
    daily.to_csv(daily_path, index=False)

    total_cost = float(
        cost_data["realized_operating_cost"].sum()
    )

    summary = {
        "study": "STAGE_4.15_SEVEN_DAY_CONTINUOUS_MPC",
        "data_status": "SYNTHETIC_EXPERIMENTAL",
        "time_steps": len(df),
        "days": int(df["day"].nunique()),
        "horizon_hours": HORIZON,
        "terminal_penalty": TERMINAL_PENALTY,
        "runtime_seconds": runtime,
        "initial_soc_pct": float(result["soc_start_pct"].iloc[0]),
        "final_soc_pct": float(result["soc_end_pct"].iloc[-1]),
        "terminal_soc_target_pct": PARAMS["terminal_soc"] * 100,
        "realized_operating_cost": total_cost,
        "grid_import_kwh": float(cost_data["grid_import_kwh"].sum()),
        "grid_export_kwh": float(cost_data["grid_export_kwh"].sum()),
        "battery_throughput_kwh": float(
            cost_data["battery_throughput_kwh"].sum()
        ),
        "curtailment_kwh": float(
            cost_data["curtailment_kwh"].sum()
        ),
        "minimum_soc_pct": float(
            min(
                result["soc_start_pct"].min(),
                result["soc_end_pct"].min(),
            )
        ),
        "maximum_soc_pct": float(
            max(
                result["soc_start_pct"].max(),
                result["soc_end_pct"].max(),
            )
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

    summary_path = OUTPUT_DIR / "seven_day_mpc_summary.csv"

    pd.DataFrame([summary]).to_csv(
        summary_path,
        index=False,
    )

    print("\n======================================")
    print("STAGE 4.15 RESULTS")
    print("======================================")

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
        f"Minimum SOC: {summary['minimum_soc_pct']:.4f}%"
    )
    print(
        f"Maximum SOC: {summary['maximum_soc_pct']:.4f}%"
    )
    print(
        f"Initial SOC: {summary['initial_soc_pct']:.4f}%"
    )
    print(
        f"Final SOC: {summary['final_soc_pct']:.4f}%"
    )

    print("\nDaily SOC continuity:")
    print(
        daily[
            ["day", "soc_start_pct", "soc_end_pct"]
        ].to_string(index=False)
    )

    if errors:
        print("\nVALIDATION FAILED:")
        for error in errors:
            print("-", error)
    else:
        print("\nVALIDATION PASSED")

    print("\nSaved:")
    print(dispatch_path)
    print(daily_path)
    print(summary_path)

    if errors:
        raise RuntimeError(
            "Stage 4.15 validation failed. "
            "Review the reported errors before continuing."
        )


if __name__ == "__main__":
    main()
