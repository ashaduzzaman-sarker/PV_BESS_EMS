
from pathlib import Path

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_414"
OUTPUT_DIR = ROOT / "results" / "stage_414"

HORIZON = 6
TERMINAL_PENALTY = 0.05
TOLERANCE = 1e-5


def validate_mpc_results(results, summary, case_name):

    required = [
        "hour",
        "pv_kw",
        "load_kw",
        "charge_kw",
        "discharge_kw",
        "grid_import_kw",
        "grid_export_kw",
        "battery_export_kw",
        "soc_start_pct",
        "soc_end_pct",
        "power_balance_residual_kw",
        "pv_allocation_residual_kw",
        "battery_energy_residual_kwh",
    ]

    missing = [c for c in required if c not in results.columns]

    if missing:
        raise ValueError(
            f"{case_name}: missing result columns: {missing}"
        )

    numeric = results.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(
            f"{case_name}: non-finite result values."
        )

    if summary["maximum_power_balance_error_kw"] > TOLERANCE:
        raise ValueError(f"{case_name}: power balance failure.")

    if summary["maximum_pv_allocation_error_kw"] > TOLERANCE:
        raise ValueError(f"{case_name}: PV allocation failure.")

    if summary["maximum_battery_energy_error_kwh"] > TOLERANCE:
        raise ValueError(f"{case_name}: battery energy failure.")

    if (
        (results["charge_kw"] > PARAMS["max_charge_kw"] + TOLERANCE)
        | (results["discharge_kw"] > PARAMS["max_discharge_kw"] + TOLERANCE)
    ).any():
        raise ValueError(f"{case_name}: battery power limit failure.")

    if (
        (results["grid_import_kw"] > PARAMS["grid_import_limit_kw"] + TOLERANCE)
        | (results["grid_export_kw"] > PARAMS["grid_export_limit_kw"] + TOLERANCE)
    ).any():
        raise ValueError(f"{case_name}: grid limit failure.")

    minimum_soc_pct = PARAMS["minimum_soc"] * 100
    maximum_soc_pct = PARAMS["maximum_soc"] * 100

    if (
        (results["soc_end_pct"] < minimum_soc_pct - TOLERANCE)
        | (results["soc_end_pct"] > maximum_soc_pct + TOLERANCE)
    ).any():
        raise ValueError(f"{case_name}: SOC limit failure.")

    if (results["battery_export_kw"].abs() > TOLERANCE).any():
        raise ValueError(f"{case_name}: battery export detected.")

    if (
        (results["charge_kw"] > TOLERANCE)
        & (results["discharge_kw"] > TOLERANCE)
    ).any():
        raise ValueError(f"{case_name}: simultaneous battery operation.")

    if (
        (results["grid_import_kw"] > TOLERANCE)
        & (results["grid_export_kw"] > TOLERANCE)
    ).any():
        raise ValueError(f"{case_name}: simultaneous grid import/export.")

    if not summary["terminal_soc_met"]:
        raise ValueError(
            f"{case_name}: terminal SOC target was not achieved."
        )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    forecast_files = sorted(
        INPUT_DIR.glob("forecast_*.csv")
    )

    forecast_files = [
        f for f in forecast_files
        if f.name != "forecast_error_summary_414.csv"
    ]

    if not forecast_files:
        raise FileNotFoundError(
            f"No forecast datasets found in {INPUT_DIR}. "
            "Run generate_forecast_robustness.py first."
        )

    print("=" * 75)
    print("STAGE 4.14A/B — MPC FORECAST ROBUSTNESS EXPERIMENT")
    print("=" * 75)

    print(f"Forecast datasets: {len(forecast_files)}")
    print(f"Prediction horizon: {HORIZON} hours")
    print(f"Terminal penalty: ${TERMINAL_PENALTY}/kWh")

    all_results = []

    for index, forecast_file in enumerate(forecast_files, start=1):

        case_name = forecast_file.stem.replace("forecast_", "")

        print("\n" + "-" * 75)
        print(f"Experiment {index}/{len(forecast_files)}: {case_name}")
        print("-" * 75)

        df = pd.read_csv(forecast_file)

        results, summary = run_mpc_ems(
            df,
            horizon=HORIZON,
            terminal_penalty=TERMINAL_PENALTY,
        )

        validate_mpc_results(
            results,
            summary,
            case_name,
        )

        results_file = (
            OUTPUT_DIR / f"mpc_results_{case_name}.csv"
        )

        results.to_csv(results_file, index=False)

        false_positive_hours = int(
            df["false_positive_pv_hours"].iloc[0]
        )

        row = {
            "forecast_case": case_name,
            "forecast_level": df["forecast_level"].iloc[0],
            "forecast_seed": int(df["forecast_seed"].iloc[0]),
            "nighttime_false_positive": bool(
                df["nighttime_false_positive"].iloc[0]
            ),
            "false_positive_pv_hours": false_positive_hours,
            "prediction_horizon_hours": HORIZON,
            "terminal_penalty": TERMINAL_PENALTY,
            **summary,
            "validation_passed": True,
        }

        all_results.append(row)

        print("Validation: PASSED")
        print(f"Objective cost: ${summary['objective_cost']:.6f}")
        print(f"Grid import: {summary['grid_import_kwh']:.4f} kWh")
        print(f"Grid export: {summary['grid_export_kwh']:.4f} kWh")
        print(
            f"Battery throughput: "
            f"{summary['battery_throughput_kwh']:.4f} kWh"
        )
        print(f"Terminal SOC: {summary['terminal_soc_pct']:.4f}%")
        print(f"Saved: {results_file}")

    comparison = pd.DataFrame(all_results)

    summary_file = OUTPUT_DIR / "mpc_robustness_comparison_v1.csv"

    comparison.to_csv(summary_file, index=False)

    # Group statistics help distinguish forecast conditions.
    grouped = (
        comparison.groupby(
            ["forecast_level", "nighttime_false_positive"]
        )
        .agg(
            experiment_count=("forecast_case", "count"),
            mean_cost=("objective_cost", "mean"),
            std_cost=("objective_cost", "std"),
            min_cost=("objective_cost", "min"),
            max_cost=("objective_cost", "max"),
            mean_grid_import=("grid_import_kwh", "mean"),
            mean_grid_export=("grid_export_kwh", "mean"),
            mean_battery_throughput=("battery_throughput_kwh", "mean"),
            mean_terminal_soc=("terminal_soc_pct", "mean"),
            terminal_success_rate=("terminal_soc_met", "mean"),
        )
        .reset_index()
    )

    grouped_file = OUTPUT_DIR / "mpc_robustness_group_summary_v1.csv"

    grouped.to_csv(grouped_file, index=False)

    print("\n" + "=" * 75)
    print("STAGE 4.14A/B — FINAL ROBUSTNESS SUMMARY")
    print("=" * 75)

    print(
        comparison[
            [
                "forecast_case",
                "objective_cost",
                "grid_import_kwh",
                "battery_throughput_kwh",
                "terminal_soc_pct",
                "terminal_soc_met",
                "validation_passed",
            ]
        ].to_string(index=False)
    )

    print("\nGrouped results:")
    print(grouped.to_string(index=False))

    print(f"\nDetailed results: {summary_file}")
    print(f"Grouped results: {grouped_file}")

    print("\nAll completed experiments passed validation.")


if __name__ == "__main__":
    main()
