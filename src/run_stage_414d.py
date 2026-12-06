from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


# ============================================================
# STAGE 4.14D — TERMINAL-PENALTY SENSITIVITY
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORECAST_DIR = PROJECT_ROOT / "data" / "forecasts" / "stage_414"
OUTPUT_DIR = PROJECT_ROOT / "results" / "stage_414d"

PREDICTION_HORIZON = 12

TERMINAL_PENALTIES = [
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
]

VALIDATION_TOLERANCE = 1e-5
TERMINAL_SOC_TOLERANCE_PCT = 0.01


def identify_forecast_case(filename):
    """Extract forecast level, seed, and false-positive condition."""

    stem = Path(filename).stem.lower()

    if "moderate" in stem:
        level = "moderate"
    elif "severe" in stem:
        level = "severe"
    else:
        level = "unknown"

    seed_match = re.search(r"seed(\d+)", stem)
    seed = int(seed_match.group(1)) if seed_match else None

    night_false_positive = "night_fp" in stem

    return level, seed, night_false_positive


def validate_results(results, summary, params):
    """Validate physical, operational, and terminal constraints."""

    checks = {}

    min_soc_pct = float(params["minimum_soc"]) * 100.0
    max_soc_pct = float(params["maximum_soc"]) * 100.0
    target_soc_pct = float(params["terminal_soc"]) * 100.0

    checks["physical_soc_limits"] = bool(
        results["soc_start_pct"].min() >= min_soc_pct - VALIDATION_TOLERANCE
        and results["soc_end_pct"].min() >= min_soc_pct - VALIDATION_TOLERANCE
        and results["soc_start_pct"].max() <= max_soc_pct + VALIDATION_TOLERANCE
        and results["soc_end_pct"].max() <= max_soc_pct + VALIDATION_TOLERANCE
    )

    checks["charge_power_limit"] = bool(
        results["charge_kw"].max()
        <= float(params["max_charge_kw"]) + VALIDATION_TOLERANCE
    )

    checks["discharge_power_limit"] = bool(
        results["discharge_kw"].max()
        <= float(params["max_discharge_kw"]) + VALIDATION_TOLERANCE
    )

    checks["grid_import_limit"] = bool(
        results["grid_import_kw"].max()
        <= float(params["grid_import_limit_kw"]) + VALIDATION_TOLERANCE
    )

    checks["grid_export_limit"] = bool(
        results["grid_export_kw"].max()
        <= float(params["grid_export_limit_kw"]) + VALIDATION_TOLERANCE
    )

    checks["no_simultaneous_battery_charge_discharge"] = bool(
        not (
            (results["charge_kw"] > VALIDATION_TOLERANCE)
            & (results["discharge_kw"] > VALIDATION_TOLERANCE)
        ).any()
    )

    checks["no_simultaneous_grid_import_export"] = bool(
        not (
            (results["grid_import_kw"] > VALIDATION_TOLERANCE)
            & (results["grid_export_kw"] > VALIDATION_TOLERANCE)
        ).any()
    )

    if "battery_export_kw" in results.columns:
        checks["no_battery_export"] = bool(
            results["battery_export_kw"].abs().max()
            <= VALIDATION_TOLERANCE
        )
    else:
        checks["no_battery_export"] = False

    checks["power_balance"] = bool(
        results["power_balance_residual_kw"].abs().max()
        <= VALIDATION_TOLERANCE
    )

    checks["pv_allocation"] = bool(
        results["pv_allocation_residual_kw"].abs().max()
        <= VALIDATION_TOLERANCE
    )

    checks["battery_energy_balance"] = bool(
        results["battery_energy_residual_kwh"].abs().max()
        <= VALIDATION_TOLERANCE
    )

    terminal_soc = float(results.iloc[-1]["soc_end_pct"])

    checks["terminal_soc"] = bool(
        abs(terminal_soc - target_soc_pct)
        <= TERMINAL_SOC_TOLERANCE_PCT
    )

    checks["solver_optimal"] = bool(
        (results["mpc_solver_status"] == "Optimal").all()
    )

    checks["objective_cost_finite"] = bool(
        np.isfinite(float(summary["objective_cost"]))
    )

    return checks


def main():
    print("=" * 75)
    print("STAGE 4.14D — TERMINAL-PENALTY SENSITIVITY")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not FORECAST_DIR.exists():
        raise FileNotFoundError(
            f"Forecast directory not found: {FORECAST_DIR}"
        )

    required_columns = [
        "hour",
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
        "pv_forecast_kw",
        "load_forecast_kw",
    ]

    forecast_files = sorted(
        path
        for path in FORECAST_DIR.glob("*.csv")
        if path.name != "forecast_error_summary_414.csv"
    )

    valid_forecast_files = []

    for path in forecast_files:
        try:
            preview = pd.read_csv(path, nrows=2)

            if all(col in preview.columns for col in required_columns):
                valid_forecast_files.append(path)

        except Exception as exc:
            print(f"Skipping unreadable file {path.name}: {exc}")

    if len(valid_forecast_files) != 20:
        raise RuntimeError(
            "Expected exactly 20 forecast datasets, but found "
            f"{len(valid_forecast_files)} valid datasets."
        )

    expected_experiments = (
        len(valid_forecast_files) * len(TERMINAL_PENALTIES)
    )

    print(f"Forecast datasets: {len(valid_forecast_files)}")
    print(f"Prediction horizon: {PREDICTION_HORIZON} hours")
    print(f"Terminal penalties: {TERMINAL_PENALTIES}")
    print(f"Expected experiments: {expected_experiments}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("-" * 75)

    detailed_records = []
    failure_records = []

    experiment_number = 0

    for forecast_path in valid_forecast_files:
        forecast_df = pd.read_csv(forecast_path)

        forecast_level, seed, night_fp = identify_forecast_case(
            forecast_path.name
        )

        for penalty in TERMINAL_PENALTIES:
            experiment_number += 1

            experiment_id = (
                f"{forecast_path.stem}"
                f"_h{PREDICTION_HORIZON}"
                f"_penalty{penalty:.2f}"
            )

            print(
                f"[{experiment_number}/{expected_experiments}] "
                f"{experiment_id}"
            )

            start_time = time.perf_counter()

            try:
                results, summary = run_mpc_ems(
                    df=forecast_df,
                    p=PARAMS.copy(),
                    horizon=PREDICTION_HORIZON,
                    terminal_penalty=penalty,
                    diagnostic_label=experiment_id,
                )

                runtime = time.perf_counter() - start_time

                checks = validate_results(
                    results,
                    summary,
                    PARAMS,
                )

                validation_passed = all(checks.values())

                result_path = (
                    OUTPUT_DIR / f"{experiment_id}_dispatch.csv"
                )

                results.to_csv(result_path, index=False)

                record = {
                    "experiment_id": experiment_id,
                    "forecast_file": forecast_path.name,
                    "forecast_level": forecast_level,
                    "seed": seed,
                    "night_false_positive": night_fp,
                    "prediction_horizon_hours": PREDICTION_HORIZON,
                    "terminal_penalty": penalty,
                    "runtime_seconds": runtime,
                    "objective_cost": summary["objective_cost"],
                    "grid_import_kwh": summary["grid_import_kwh"],
                    "grid_export_kwh": summary["grid_export_kwh"],
                    "battery_charge_kwh": summary["battery_charge_kwh"],
                    "battery_discharge_kwh": summary[
                        "battery_discharge_kwh"
                    ],
                    "battery_throughput_kwh": summary[
                        "battery_throughput_kwh"
                    ],
                    "pv_curtailment_kwh": summary["pv_curtailment_kwh"],
                    "minimum_soc_pct": summary["minimum_soc_pct"],
                    "maximum_soc_pct": summary["maximum_soc_pct"],
                    "terminal_soc_pct": summary["terminal_soc_pct"],
                    "terminal_soc_target_pct": summary[
                        "terminal_soc_target_pct"
                    ],
                    "terminal_soc_met": summary["terminal_soc_met"],
                    "maximum_power_balance_error_kw": summary[
                        "maximum_power_balance_error_kw"
                    ],
                    "maximum_pv_allocation_error_kw": summary[
                        "maximum_pv_allocation_error_kw"
                    ],
                    "maximum_battery_energy_error_kwh": summary[
                        "maximum_battery_energy_error_kwh"
                    ],
                    "validation_passed": validation_passed,
                    "result_file": result_path.name,
                }

                for check_name, check_value in checks.items():
                    record[f"check_{check_name}"] = check_value

                detailed_records.append(record)

                print(
                    f"    Cost=${summary['objective_cost']:.6f} | "
                    f"Throughput={summary['battery_throughput_kwh']:.4f} kWh | "
                    f"Terminal SOC={summary['terminal_soc_pct']:.4f}% | "
                    f"Validation={'PASS' if validation_passed else 'FAIL'}"
                )

            except Exception as exc:
                runtime = time.perf_counter() - start_time

                failure_records.append({
                    "experiment_id": experiment_id,
                    "forecast_file": forecast_path.name,
                    "forecast_level": forecast_level,
                    "seed": seed,
                    "night_false_positive": night_fp,
                    "prediction_horizon_hours": PREDICTION_HORIZON,
                    "terminal_penalty": penalty,
                    "runtime_seconds": runtime,
                    "error": repr(exc),
                })

                print(f"    FAILED: {exc}")

    # --------------------------------------------------------
    # SAVE DETAILED RESULTS
    # --------------------------------------------------------

    detailed_df = pd.DataFrame(detailed_records)

    detailed_path = (
        OUTPUT_DIR / "terminal_penalty_detailed_v1.csv"
    )

    detailed_df.to_csv(detailed_path, index=False)

    failures_df = pd.DataFrame(failure_records)

    failures_path = (
        OUTPUT_DIR / "terminal_penalty_failures_v1.csv"
    )

    failures_df.to_csv(failures_path, index=False)

    # --------------------------------------------------------
    # GROUP SUMMARY BY PENALTY
    # --------------------------------------------------------

    if not detailed_df.empty:
        grouped = (
            detailed_df.groupby("terminal_penalty")
            .agg(
                experiments=("experiment_id", "count"),
                validation_passes=("validation_passed", "sum"),
                mean_runtime_seconds=("runtime_seconds", "mean"),
                std_runtime_seconds=("runtime_seconds", "std"),
                mean_objective_cost=("objective_cost", "mean"),
                std_objective_cost=("objective_cost", "std"),
                minimum_objective_cost=("objective_cost", "min"),
                maximum_objective_cost=("objective_cost", "max"),
                mean_grid_import_kwh=("grid_import_kwh", "mean"),
                mean_grid_export_kwh=("grid_export_kwh", "mean"),
                mean_battery_throughput_kwh=(
                    "battery_throughput_kwh", "mean"
                ),
                std_battery_throughput_kwh=(
                    "battery_throughput_kwh", "std"
                ),
                mean_minimum_soc_pct=("minimum_soc_pct", "mean"),
                mean_maximum_soc_pct=("maximum_soc_pct", "mean"),
                mean_terminal_soc_pct=("terminal_soc_pct", "mean"),
            )
            .reset_index()
        )

        grouped["validation_success_rate_pct"] = (
            100.0
            * grouped["validation_passes"]
            / grouped["experiments"]
        )

        grouped_path = (
            OUTPUT_DIR / "terminal_penalty_summary_v1.csv"
        )

        grouped.to_csv(grouped_path, index=False)

        # ----------------------------------------------------
        # GROUP SUMMARY BY FORECAST LEVEL AND PENALTY
        # ----------------------------------------------------

        by_forecast = (
            detailed_df.groupby(
                ["forecast_level", "terminal_penalty"]
            )
            .agg(
                experiments=("experiment_id", "count"),
                validation_passes=("validation_passed", "sum"),
                mean_objective_cost=("objective_cost", "mean"),
                std_objective_cost=("objective_cost", "std"),
                mean_runtime_seconds=("runtime_seconds", "mean"),
                mean_battery_throughput_kwh=(
                    "battery_throughput_kwh", "mean"
                ),
                mean_terminal_soc_pct=("terminal_soc_pct", "mean"),
            )
            .reset_index()
        )

        by_forecast["validation_success_rate_pct"] = (
            100.0
            * by_forecast["validation_passes"]
            / by_forecast["experiments"]
        )

        by_forecast_path = (
            OUTPUT_DIR / "terminal_penalty_by_forecast_v1.csv"
        )

        by_forecast.to_csv(by_forecast_path, index=False)

        # ----------------------------------------------------
        # PAIRED COMPARISON AGAINST CURRENT PENALTY = 0.05
        # ----------------------------------------------------

        baseline = detailed_df[
            detailed_df["terminal_penalty"] == 0.05
        ][["forecast_file", "objective_cost"]].rename(
            columns={"objective_cost": "baseline_cost_005"}
        )

        paired = detailed_df.merge(
            baseline,
            on="forecast_file",
            how="left",
        )

        paired["cost_difference_vs_005"] = (
            paired["objective_cost"] - paired["baseline_cost_005"]
        )

        paired["cost_change_percent_vs_005"] = (
            100.0
            * paired["cost_difference_vs_005"]
            / paired["baseline_cost_005"]
        )

        paired_path = (
            OUTPUT_DIR / "terminal_penalty_paired_comparison_v1.csv"
        )

        paired.to_csv(paired_path, index=False)

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("STAGE 4.14D COMPLETED")
    print("=" * 75)

    print(f"Experiments completed: {len(detailed_records)}/{expected_experiments}")
    print(f"Failed experiments: {len(failure_records)}")

    if not detailed_df.empty:
        print(
            "Validation passes: "
            f"{int(detailed_df['validation_passed'].sum())} / "
            f"{len(detailed_df)}"
        )

        if "grouped" in locals():
            print("\nTerminal-penalty summary:")
            print(grouped.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
