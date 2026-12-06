
from pathlib import Path
import sys
import time
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FORECAST_DIR = PROJECT_ROOT / "data" / "forecasts" / "stage_414"
OUTPUT_DIR = PROJECT_ROOT / "results" / "stage_414c"

sys.path.insert(0, str(SRC_DIR))

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


HORIZONS = [3, 6, 12, 24]
TERMINAL_PENALTY = 0.05

REQUIRED_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
    "pv_forecast_kw",
    "load_forecast_kw",
]


def load_forecast_files():
    files = sorted(FORECAST_DIR.glob("forecast_*.csv"))

    # Explicitly exclude the forecast error summary.
    files = [
        f for f in files
        if f.name != "forecast_error_summary_414.csv"
    ]

    valid_files = []

    for file_path in files:
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            print(f"Skipping unreadable file: {file_path.name}: {exc}")
            continue

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            print(
                f"Skipping {file_path.name}: "
                f"missing columns {missing}"
            )
            continue

        if df.empty:
            print(f"Skipping empty file: {file_path.name}")
            continue

        valid_files.append(file_path)

    if len(valid_files) != 20:
        raise RuntimeError(
            f"Expected 20 valid forecast datasets, "
            f"but found {len(valid_files)}. "
            f"Check {FORECAST_DIR}"
        )

    return valid_files


def validate_results(results, summary):
    p = PARAMS
    errors = []

    required_output = [
        "power_balance_residual_kw",
        "pv_allocation_residual_kw",
        "battery_energy_residual_kwh",
        "soc_start_pct",
        "soc_end_pct",
        "charge_kw",
        "discharge_kw",
        "grid_import_kw",
        "grid_export_kw",
    ]

    missing = [
        col for col in required_output
        if col not in results.columns
    ]

    if missing:
        raise ValueError(
            f"Missing MPC output columns: {missing}"
        )

    tol = 1e-5

    max_power_error = results[
        "power_balance_residual_kw"
    ].abs().max()

    max_pv_error = results[
        "pv_allocation_residual_kw"
    ].abs().max()

    max_battery_error = results[
        "battery_energy_residual_kwh"
    ].abs().max()

    if max_power_error > tol:
        errors.append("Power balance residual exceeded tolerance")

    if max_pv_error > tol:
        errors.append("PV allocation residual exceeded tolerance")

    if max_battery_error > tol:
        errors.append("Battery energy residual exceeded tolerance")

    min_soc = min(
        results["soc_start_pct"].min(),
        results["soc_end_pct"].min()
    )
    max_soc = max(
        results["soc_start_pct"].max(),
        results["soc_end_pct"].max()
    )

    min_allowed = p["minimum_soc"] * 100
    max_allowed = p["maximum_soc"] * 100

    if min_soc < min_allowed - 1e-4:
        errors.append("Minimum SOC limit violated")

    if max_soc > max_allowed + 1e-4:
        errors.append("Maximum SOC limit violated")

    if results["charge_kw"].max() > p["max_charge_kw"] + tol:
        errors.append("Maximum battery charge power exceeded")

    if results["discharge_kw"].max() > p["max_discharge_kw"] + tol:
        errors.append("Maximum battery discharge power exceeded")

    if results["grid_import_kw"].max() > p["grid_import_limit_kw"] + tol:
        errors.append("Grid import limit exceeded")

    if results["grid_export_kw"].max() > p["grid_export_limit_kw"] + tol:
        errors.append("Grid export limit exceeded")

    if (
        (results["charge_kw"] > tol)
        & (results["discharge_kw"] > tol)
    ).any():
        errors.append("Simultaneous battery charging and discharging")

    if (
        (results["grid_import_kw"] > tol)
        & (results["grid_export_kw"] > tol)
    ).any():
        errors.append("Simultaneous grid import and export")

    if "battery_to_grid_kw" in results.columns:
        if results["battery_to_grid_kw"].abs().max() > tol:
            errors.append("Battery-to-grid export detected")

    terminal_soc = results["soc_end_pct"].iloc[-1]
    target_soc = p["terminal_soc"] * 100

    terminal_met = abs(terminal_soc - target_soc) <= 0.01

    if not terminal_met:
        errors.append(
            f"Terminal SOC target missed: "
            f"{terminal_soc:.4f}% vs {target_soc:.4f}%"
        )

    return {
        "validation_passed": len(errors) == 0,
        "validation_errors": "; ".join(errors),
        "max_power_residual_kw": max_power_error,
        "max_pv_residual_kw": max_pv_error,
        "max_battery_residual_kwh": max_battery_error,
        "minimum_soc_pct": min_soc,
        "maximum_soc_pct": max_soc,
        "terminal_soc_pct": terminal_soc,
        "terminal_soc_met": terminal_met,
    }


def main():
    print("=" * 75)
    print("STAGE 4.14C — MPC PREDICTION-HORIZON SENSITIVITY")
    print("=" * 75)

    if not FORECAST_DIR.exists():
        raise FileNotFoundError(
            f"Forecast directory not found: {FORECAST_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    forecast_files = load_forecast_files()

    print(f"Valid forecast datasets: {len(forecast_files)}")
    print(f"Prediction horizons: {HORIZONS}")
    print(
        f"Intermediate terminal penalty: "
        f"${TERMINAL_PENALTY:.2f}/kWh"
    )

    detailed_rows = []

    total_runs = len(forecast_files) * len(HORIZONS)
    completed = 0

    for horizon in HORIZONS:
        print("\n" + "=" * 75)
        print(f"PREDICTION HORIZON: {horizon} HOURS")
        print("=" * 75)

        for file_path in forecast_files:
            forecast_case = file_path.stem.replace(
                "forecast_", ""
            )

            df = pd.read_csv(file_path)


            start_time = time.perf_counter()

            try:
                results, summary = run_mpc_ems(
                    df,
                    PARAMS,
                    horizon=horizon,
                    terminal_penalty=TERMINAL_PENALTY,
                )

            except RuntimeError as exc:
                runtime = time.perf_counter() - start_time

                failure_row = {
                    "forecast_case": forecast_case,
                    "prediction_horizon_hours": horizon,
                    "terminal_penalty_per_kwh": TERMINAL_PENALTY,
                    "runtime_seconds": runtime,
                    "validation_passed": False,
                    "validation_errors": str(exc),
                    "solver_status": "FAILED",
                }

                detailed_rows.append(failure_row)

                completed += 1

                print(
                    f"[{completed}/{total_runs}] "
                    f"{forecast_case:<38} "
                    f"Horizon={horizon} "
                    f"FAILED: {exc}"
                )

                continue

            runtime = time.perf_counter() - start_time

            validation = validate_results(results, summary)

            results.to_csv(
                OUTPUT_DIR
                / f"{forecast_case}_h{horizon}_results.csv",
                index=False,
            )

            row = {
                "forecast_case": forecast_case,
                "prediction_horizon_hours": horizon,
                "terminal_penalty_per_kwh": TERMINAL_PENALTY,
                "runtime_seconds": runtime,
                **summary,
                **validation,
            }

            detailed_rows.append(row)

            completed += 1

            status = (
                "PASS"
                if validation["validation_passed"]
                else "FAIL"
            )

            cost = summary.get("total_cost", summary.get("objective_cost", float("nan")))
            terminal = validation["terminal_soc_pct"]

            print(
                f"[{completed}/{total_runs}] "
                f"{forecast_case:<38} "
                f"Cost={cost:.6f} "
                f"Terminal SOC={terminal:.3f}% "
                f"Runtime={runtime:.3f}s "
                f"{status}"
            )

            if not validation["validation_passed"]:
                print(
                    "  Validation issue:",
                    validation["validation_errors"]
                )

    detailed = pd.DataFrame(detailed_rows)

    detailed_path = (
        OUTPUT_DIR / "horizon_sensitivity_detailed_v1.csv"
    )
    detailed.to_csv(detailed_path, index=False)

    # Aggregate across all forecast datasets for each horizon.
    numeric_columns = [
        "runtime_seconds",
        "max_power_residual_kw",
        "max_pv_residual_kw",
        "max_battery_residual_kwh",
        "minimum_soc_pct",
        "maximum_soc_pct",
        "terminal_soc_pct",
    ]

    # Detect the actual cost column returned by the MPC summary.
    cost_candidates = ["total_cost", "objective_cost", "cost"]
    cost_column = next(
        (c for c in cost_candidates if c in detailed.columns),
        None
    )

    if cost_column:
        numeric_columns.append(cost_column)

    if "battery_throughput_kwh" in detailed.columns:
        numeric_columns.append("battery_throughput_kwh")

    summary_rows = []

    for horizon, group in detailed.groupby(
        "prediction_horizon_hours"
    ):
        row = {
            "prediction_horizon_hours": horizon,
            "experiments": len(group),
            "validation_passes": int(
                group["validation_passed"].sum()
            ),
            "validation_success_rate_pct": (
                group["validation_passed"].mean() * 100
            ),
        }

        for col in numeric_columns:
            if col in group.columns:
                row[f"mean_{col}"] = group[col].mean()
                row[f"std_{col}"] = group[col].std()

        summary_rows.append(row)

    horizon_summary = pd.DataFrame(summary_rows)

    horizon_summary.to_csv(
        OUTPUT_DIR / "horizon_sensitivity_summary_v1.csv",
        index=False,
    )

    # Breakdown by forecast severity and nighttime false-positive condition.
    detailed["forecast_level"] = detailed[
        "forecast_case"
    ].str.extract(r"^(moderate|severe)")

    detailed["night_false_positive"] = detailed[
        "forecast_case"
    ].str.contains("night_fp")

    condition_rows = []

    group_columns = [
        "prediction_horizon_hours",
        "forecast_level",
        "night_false_positive",
    ]

    for keys, group in detailed.groupby(group_columns):
        horizon, level, night_fp = keys

        row = {
            "prediction_horizon_hours": horizon,
            "forecast_level": level,
            "night_false_positive": night_fp,
            "experiments": len(group),
            "validation_passes": int(
                group["validation_passed"].sum()
            ),
        }

        if cost_column:
            row["mean_cost"] = group[cost_column].mean()
            row["std_cost"] = group[cost_column].std()

        row["mean_runtime_seconds"] = group[
            "runtime_seconds"
        ].mean()

        row["mean_terminal_soc_pct"] = group[
            "terminal_soc_pct"
        ].mean()

        condition_rows.append(row)

    pd.DataFrame(condition_rows).to_csv(
        OUTPUT_DIR / "horizon_sensitivity_by_condition_v1.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("STAGE 4.14C COMPLETED")
    print("=" * 75)

    print(f"Experiments completed: {completed}/{total_runs}")
    print(
        "Validation passes:",
        int(detailed["validation_passed"].sum()),
        "/",
        len(detailed),
    )

    print("\nHorizon summary:")
    print(horizon_summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
