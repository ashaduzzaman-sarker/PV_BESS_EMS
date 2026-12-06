
from pathlib import Path
import time
import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_414e"
OUTPUT_DIR = ROOT / "results" / "stage_414e"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 12
TERMINAL_PENALTY = 0.25

EXPECTED_EXPERIMENTS = 60
TOL = 1e-5

REQUIRED_INPUT_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
]

REQUIRED_RESULT_COLUMNS = [
    "hour",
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

LEVELS = ["perfect", "moderate", "severe"]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def maximum_absolute(series):
    values = np.asarray(series, dtype=float)

    if len(values) == 0:
        return 0.0

    return float(np.max(np.abs(values)))


def validate_experiment(df, result):
    errors = []

    missing = [
        col for col in REQUIRED_RESULT_COLUMNS
        if col not in result.columns
    ]

    if missing:
        return [f"Missing result columns: {missing}"]

    numeric = result[REQUIRED_RESULT_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        errors.append("Non-finite result values")

    if len(result) != len(df):
        errors.append("Input/output time-step count mismatch")
        return errors

    # Physical SOC limits.
    soc_values = np.concatenate([
        result["soc_start_pct"].to_numpy(dtype=float),
        result["soc_end_pct"].to_numpy(dtype=float),
    ])

    if (
        soc_values.min() < PARAMS["minimum_soc"] * 100 - TOL
        or soc_values.max() > PARAMS["maximum_soc"] * 100 + TOL
    ):
        errors.append("Physical SOC limit violation")

    # Battery power limits.
    if (
        result["charge_kw"].max()
        > PARAMS["max_charge_kw"] + TOL
    ):
        errors.append("Maximum battery charging power exceeded")

    if (
        result["discharge_kw"].max()
        > PARAMS["max_discharge_kw"] + TOL
    ):
        errors.append("Maximum battery discharging power exceeded")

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

    # No simultaneous battery charging and discharging.
    simultaneous_battery = (
        (result["charge_kw"] > TOL)
        & (result["discharge_kw"] > TOL)
    )

    if simultaneous_battery.any():
        errors.append("Simultaneous battery charging/discharging")

    # No simultaneous grid import and export.
    simultaneous_grid = (
        (result["grid_import_kw"] > TOL)
        & (result["grid_export_kw"] > TOL)
    )

    if simultaneous_grid.any():
        errors.append("Simultaneous grid import/export")

    # Explicitly check battery export if the column exists.
    for column in [
        "battery_to_grid_kw",
        "battery_export_kw",
    ]:
        if column in result.columns:
            if result[column].abs().max() > TOL:
                errors.append(f"Battery export detected: {column}")

    # Energy and power balance.
    residual_columns = [
        "power_balance_residual_kw",
        "pv_allocation_residual_kw",
        "battery_energy_residual_kwh",
    ]

    for column in residual_columns:
        if maximum_absolute(result[column]) > TOL:
            errors.append(f"Balance residual exceeded tolerance: {column}")

    # Terminal SOC.
    terminal_soc = float(result["soc_end_pct"].iloc[-1])
    target_soc = PARAMS["terminal_soc"] * 100

    if abs(terminal_soc - target_soc) > 0.01:
        errors.append(
            f"Terminal SOC target not met: {terminal_soc:.6f}%"
        )

    return errors


def calculate_realized_metrics(df, result):
    dt = float(PARAMS["time_step_hours"])

    charge = result["charge_kw"].to_numpy(dtype=float)
    discharge = result["discharge_kw"].to_numpy(dtype=float)
    grid_import = result["grid_import_kw"].to_numpy(dtype=float)
    grid_export = result["grid_export_kw"].to_numpy(dtype=float)
    curtailment = result["curtailment_kw"].to_numpy(dtype=float)

    actual_buy = df["buy_price"].to_numpy(dtype=float)
    actual_sell = df["sell_price"].to_numpy(dtype=float)

    # Always evaluate using actual realized tariffs.
    energy_purchase_cost = float(
        np.sum(grid_import * actual_buy) * dt
    )

    export_revenue = float(
        np.sum(grid_export * actual_sell) * dt
    )

    throughput = float(
        np.sum(charge + discharge) * dt
    )

    curtailment_energy = float(
        np.sum(curtailment) * dt
    )

    throughput_cost = (
        throughput * PARAMS["battery_throughput_cost"]
    )

    curtailment_cost = (
        curtailment_energy * PARAMS["curtailment_cost"]
    )

    realized_cost = (
        energy_purchase_cost
        - export_revenue
        + throughput_cost
        + curtailment_cost
    )

    return {
        "realized_cost": realized_cost,
        "energy_purchase_cost": energy_purchase_cost,
        "export_revenue": export_revenue,
        "grid_import_kwh": float(np.sum(grid_import) * dt),
        "grid_export_kwh": float(np.sum(grid_export) * dt),
        "battery_charge_kwh": float(np.sum(charge) * dt),
        "battery_discharge_kwh": float(np.sum(discharge) * dt),
        "battery_throughput_kwh": throughput,
        "curtailment_kwh": curtailment_energy,
        "throughput_cost": throughput_cost,
        "curtailment_cost": curtailment_cost,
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
        "terminal_soc_pct": float(result["soc_end_pct"].iloc[-1]),
        "max_power_residual_kw": maximum_absolute(
            result["power_balance_residual_kw"]
        ),
        "max_pv_residual_kw": maximum_absolute(
            result["pv_allocation_residual_kw"]
        ),
        "max_battery_residual_kwh": maximum_absolute(
            result["battery_energy_residual_kwh"]
        ),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    files = sorted(
        path for path in INPUT_DIR.glob("*.csv")
        if "_tariff_" in path.stem
    )

    if len(files) != EXPECTED_EXPERIMENTS:
        raise ValueError(
            f"Expected {EXPECTED_EXPERIMENTS} experiment files, "
            f"but found {len(files)}."
        )

    detailed_rows = []
    failure_rows = []

    passed = 0
    failed = 0

    print("\n======================================")
    print("STAGE 4.14E — MPC TARIFF ROBUSTNESS")
    print("======================================")
    print(f"Experiments: {len(files)}")
    print(f"MPC horizon: {HORIZON} hours")
    print(f"Terminal penalty: {TERMINAL_PENALTY}")
    print()

    for index, path in enumerate(files, start=1):

        print(
            f"[{index}/{len(files)}] Running {path.name}"
        )

        try:
            df = pd.read_csv(path)

            missing = [
                col for col in REQUIRED_INPUT_COLUMNS
                if col not in df.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing input columns: {missing}"
                )

            for col in REQUIRED_INPUT_COLUMNS:
                df[col] = pd.to_numeric(df[col], errors="raise")

            if not np.isfinite(
                df[REQUIRED_INPUT_COLUMNS].to_numpy(dtype=float)
            ).all():
                raise ValueError("Non-finite input data")

            start_time = time.perf_counter()

            result, _ = run_mpc_ems(
                df,
                PARAMS,
                horizon=HORIZON,
                terminal_penalty=TERMINAL_PENALTY,
            )

            runtime = time.perf_counter() - start_time

            if not isinstance(result, pd.DataFrame):
                raise TypeError(
                    "run_mpc_ems did not return a DataFrame "
                    "as its first return value."
                )

            errors = validate_experiment(df, result)

            metrics = calculate_realized_metrics(df, result)

            tariff_level = path.stem.rsplit(
                "_tariff_", 1
            )[1]

            source_case = path.stem.rsplit(
                "_tariff_", 1
            )[0]

            if tariff_level not in LEVELS:
                raise ValueError(
                    f"Unknown tariff forecast level: {tariff_level}"
                )

            pv_load_level = (
                "moderate"
                if source_case.startswith("forecast_moderate")
                else "severe"
                if source_case.startswith("forecast_severe")
                else "unknown"
            )

            result_path = (
                OUTPUT_DIR / f"{path.stem}_dispatch.csv"
            )

            result.to_csv(result_path, index=False)

            row = {
                "experiment_file": path.name,
                "source_case": source_case,
                "pv_load_forecast_level": pv_load_level,
                "tariff_forecast_level": tariff_level,
                "horizon_hours": HORIZON,
                "terminal_penalty": TERMINAL_PENALTY,
                "runtime_seconds": runtime,
                "validation_pass": len(errors) == 0,
                "validation_errors": "; ".join(errors),
                "dispatch_file": result_path.name,
                **metrics,
            }

            detailed_rows.append(row)

            if errors:
                failed += 1
                failure_rows.append(row)
                print("  VALIDATION FAILED:", "; ".join(errors))
            else:
                passed += 1
                print(
                    f"  PASS | Cost: ${metrics['realized_cost']:.6f} "
                    f"| Terminal SOC: "
                    f"{metrics['terminal_soc_pct']:.4f}% "
                    f"| Runtime: {runtime:.3f}s"
                )

        except Exception as exc:
            failed += 1

            failure_rows.append({
                "experiment_file": path.name,
                "error": repr(exc),
            })

            print(f"  ERROR: {exc}")

    # ========================================================
    # SAVE DETAILED RESULTS
    # ========================================================

    detailed = pd.DataFrame(detailed_rows)

    detailed_path = (
        OUTPUT_DIR / "tariff_robustness_detailed_414e.csv"
    )

    detailed.to_csv(detailed_path, index=False)

    failures_path = (
        OUTPUT_DIR / "tariff_robustness_failures_414e.csv"
    )

    pd.DataFrame(failure_rows).to_csv(
        failures_path,
        index=False,
    )

    if detailed.empty:
        raise RuntimeError(
            "No successful experiment results were generated."
        )

    # ========================================================
    # GROUPED SUMMARY
    # ========================================================

    grouped = (
        detailed.groupby(
            ["pv_load_forecast_level", "tariff_forecast_level"]
        )
        .agg(
            experiments=("experiment_file", "count"),
            mean_cost=("realized_cost", "mean"),
            std_cost=("realized_cost", "std"),
            min_cost=("realized_cost", "min"),
            max_cost=("realized_cost", "max"),
            mean_grid_import=("grid_import_kwh", "mean"),
            mean_grid_export=("grid_export_kwh", "mean"),
            mean_throughput=("battery_throughput_kwh", "mean"),
            mean_runtime=("runtime_seconds", "mean"),
            mean_terminal_soc=("terminal_soc_pct", "mean"),
            validation_pass_rate=("validation_pass", "mean"),
        )
        .reset_index()
    )

    grouped_path = (
        OUTPUT_DIR / "tariff_robustness_group_summary_414e.csv"
    )

    grouped.to_csv(grouped_path, index=False)

    # ========================================================
    # PAIRED COMPARISON
    # ========================================================

    pivot = detailed.pivot(
        index="source_case",
        columns="tariff_forecast_level",
        values="realized_cost",
    ).reset_index()

    if all(level in pivot.columns for level in LEVELS):
        pivot["moderate_minus_perfect"] = (
            pivot["moderate"] - pivot["perfect"]
        )

        pivot["severe_minus_perfect"] = (
            pivot["severe"] - pivot["perfect"]
        )

        pivot["severe_minus_moderate"] = (
            pivot["severe"] - pivot["moderate"]
        )

    paired_path = (
        OUTPUT_DIR / "tariff_robustness_paired_414e.csv"
    )

    pivot.to_csv(paired_path, index=False)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n======================================")
    print("STAGE 4.14E COMPLETED")
    print("======================================")

    print(f"Experiments attempted: {len(files)}")
    print(f"Results recorded: {len(detailed)}")
    print(f"Validation passed: {passed}")
    print(f"Failed or errored: {failed}")

    print("\nGrouped results:")
    print(grouped.to_string(index=False))

    print("\nPaired cost differences:")
    if "moderate_minus_perfect" in pivot.columns:
        print(
            pivot[
                [
                    "moderate_minus_perfect",
                    "severe_minus_perfect",
                    "severe_minus_moderate",
                ]
            ].describe().to_string()
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nSaved files:")
    print(detailed_path)
    print(grouped_path)
    print(paired_path)
    print(failures_path)


if __name__ == "__main__":
    main()
