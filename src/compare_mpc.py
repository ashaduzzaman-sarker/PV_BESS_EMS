
from pathlib import Path

import pandas as pd

from mpc_optimizer import run_mpc_ems


ROOT = Path(__file__).resolve().parents[1]
FORECAST_DIR = ROOT / "data" / "forecasts"
OUTPUT_DIR = ROOT / "results" / "mpc_study_v1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_CASES = [
    "perfect",
    "moderate",
    "severe",
]

PREDICTION_HORIZON = 6
TERMINAL_PENALTY = 0.05


def validate_results(results, summary, case_name):
    required = [
        "hour",
        "pv_kw",
        "load_kw",
        "charge_kw",
        "discharge_kw",
        "grid_import_kw",
        "grid_export_kw",
        "soc_start_pct",
        "soc_end_pct",
        "power_balance_residual_kw",
        "pv_allocation_residual_kw",
        "battery_energy_residual_kwh",
    ]

    missing = [c for c in required if c not in results.columns]

    if missing:
        raise ValueError(f"{case_name}: missing result columns {missing}")

    numeric = results.select_dtypes(include="number")

    if not numeric.empty and not numeric.to_numpy().size == 0:
        if not __import__("numpy").isfinite(numeric.to_numpy()).all():
            raise ValueError(f"{case_name}: non-finite numerical output.")

    tolerance = 1e-5

    if summary["maximum_power_balance_error_kw"] > tolerance:
        raise ValueError(f"{case_name}: power balance validation failed.")

    if summary["maximum_pv_allocation_error_kw"] > tolerance:
        raise ValueError(f"{case_name}: PV allocation validation failed.")

    if summary["maximum_battery_energy_error_kwh"] > tolerance:
        raise ValueError(f"{case_name}: battery energy validation failed.")

    if (results["charge_kw"] > 5.0 + tolerance).any():
        raise ValueError(f"{case_name}: charge power limit exceeded.")

    if (results["discharge_kw"] > 5.0 + tolerance).any():
        raise ValueError(f"{case_name}: discharge power limit exceeded.")

    if (results["battery_export_kw"].abs() > tolerance).any():
        raise ValueError(f"{case_name}: battery export detected.")

    if (
        (results["soc_end_pct"] < 20.0 - tolerance)
        | (results["soc_end_pct"] > 90.0 + tolerance)
    ).any():
        raise ValueError(f"{case_name}: physical SOC limit violated.")

    if (
        (results["charge_kw"] > tolerance)
        & (results["discharge_kw"] > tolerance)
    ).any():
        raise ValueError(f"{case_name}: simultaneous battery operation.")

    if (
        (results["grid_import_kw"] > tolerance)
        & (results["grid_export_kw"] > tolerance)
    ).any():
        raise ValueError(f"{case_name}: simultaneous grid import/export.")

    print(f"Validation passed: {case_name}")


def main():

    print("=" * 75)
    print("STAGE 4.13 — FORECAST-AWARE MILP / MPC EXPERIMENT")
    print("=" * 75)

    print(f"Prediction horizon: {PREDICTION_HORIZON} hours")
    print(f"Intermediate terminal penalty: ${TERMINAL_PENALTY}/kWh")

    all_summaries = []

    for case in FORECAST_CASES:

        input_file = FORECAST_DIR / f"forecast_{case}.csv"

        if not input_file.exists():
            raise FileNotFoundError(
                f"Forecast file not found: {input_file}"
            )

        df = pd.read_csv(input_file)

        print("\n" + "-" * 75)
        print(f"Forecast case: {case}")
        print("-" * 75)

        results, summary = run_mpc_ems(
            df,
            horizon=PREDICTION_HORIZON,
            terminal_penalty=TERMINAL_PENALTY,
        )

        validate_results(results, summary, case)

        results_file = OUTPUT_DIR / f"mpc_results_{case}.csv"
        results.to_csv(results_file, index=False)

        summary_row = {
            "forecast_case": case,
            "prediction_horizon_hours": PREDICTION_HORIZON,
            "terminal_penalty": TERMINAL_PENALTY,
            **summary,
        }

        all_summaries.append(summary_row)

        print(f"Objective cost: ${summary['objective_cost']:.6f}")
        print(
            f"Grid import: {summary['grid_import_kwh']:.6f} kWh"
        )
        print(
            f"Grid export: {summary['grid_export_kwh']:.6f} kWh"
        )
        print(
            f"Battery throughput: "
            f"{summary['battery_throughput_kwh']:.6f} kWh"
        )
        print(
            f"Terminal SOC: {summary['terminal_soc_pct']:.4f}%"
        )
        print(
            f"Terminal target met: {summary['terminal_soc_met']}"
        )
        print(
            "Maximum power residual: "
            f"{summary['maximum_power_balance_error_kw']:.3e} kW"
        )
        print(
            "Maximum PV residual: "
            f"{summary['maximum_pv_allocation_error_kw']:.3e} kW"
        )
        print(
            "Maximum battery residual: "
            f"{summary['maximum_battery_energy_error_kwh']:.3e} kWh"
        )
        print(f"Saved: {results_file}")

    comparison = pd.DataFrame(all_summaries)

    summary_file = OUTPUT_DIR / "mpc_comparison_v1.csv"
    comparison.to_csv(summary_file, index=False)

    print("\n" + "=" * 75)
    print("FORECAST-AWARE MPC COMPARISON")
    print("=" * 75)

    print(
        comparison[
            [
                "forecast_case",
                "objective_cost",
                "grid_import_kwh",
                "grid_export_kwh",
                "battery_throughput_kwh",
                "terminal_soc_pct",
                "terminal_soc_met",
                "maximum_power_balance_error_kw",
                "maximum_battery_energy_error_kwh",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved summary: {summary_file}")


if __name__ == "__main__":
    main()
