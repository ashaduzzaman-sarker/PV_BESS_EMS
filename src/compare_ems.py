
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS, optimize_ems
from rule_based_ems import run_rule_based_ems
from rule_based_ems_terminal import run_terminal_rule_based_ems


# ============================================================
# 1. PROJECT PATHS AND VERSION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Change this value for future benchmark versions.
BENCHMARK_VERSION = "v3"


# ============================================================
# 2. REQUIRED COLUMNS
# ============================================================

INPUT_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
]

OUTPUT_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "pv_used_kw",
    "curtailment_kw",
    "charge_kw",
    "discharge_kw",
    "grid_import_kw",
    "grid_export_kw",
    "soc_start_pct",
    "soc_end_pct",
    "power_balance_residual_kw",
    "pv_allocation_residual_kw",
]


# ============================================================
# 3. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    missing = [
        col for col in INPUT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing input columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    for col in INPUT_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[INPUT_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Input dataset contains non-finite values."
        )

    if (df["pv_kw"] < 0).any():
        raise ValueError("PV power cannot be negative.")

    if (df["load_kw"] < 0).any():
        raise ValueError("Load power cannot be negative.")

    if (df["buy_price"] < 0).any():
        raise ValueError("Buy price cannot be negative.")

    if (df["sell_price"] < 0).any():
        raise ValueError("Sell price cannot be negative.")

    return df.reset_index(drop=True)


# ============================================================
# 4. VALIDATE CONTROLLER OUTPUT
# ============================================================

def validate_controller_output(
    results,
    controller_name,
    df
):

    if not isinstance(results, pd.DataFrame):
        raise TypeError(
            f"{controller_name} did not return a DataFrame."
        )

    if len(results) != len(df):
        raise ValueError(
            f"{controller_name} returned {len(results)} rows, "
            f"but the input contains {len(df)} rows."
        )

    missing = [
        col for col in OUTPUT_COLUMNS
        if col not in results.columns
    ]

    if missing:
        raise ValueError(
            f"{controller_name} is missing columns: {missing}\n"
            f"Available columns: {results.columns.tolist()}"
        )

    results = results.reset_index(drop=True).copy()

    numeric_columns = [
        col for col in OUTPUT_COLUMNS
        if col != "hour"
    ]

    for col in numeric_columns:
        results[col] = pd.to_numeric(
            results[col],
            errors="raise"
        )

    if not np.isfinite(
        results[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{controller_name} contains non-finite outputs."
        )

    for col in ["hour", "pv_kw", "load_kw"]:
        if not np.allclose(
            results[col].to_numpy(dtype=float),
            df[col].to_numpy(dtype=float)
        ):
            raise ValueError(
                f"{controller_name}: {col} does not match "
                "the input dataset."
            )

    return results


# ============================================================
# 5. COMMON OBJECTIVE COST
# ============================================================

def calculate_objective_cost(
    results,
    df,
    params
):

    dt = params["time_step_hours"]

    grid_purchase_cost = np.sum(
        df["buy_price"].to_numpy()
        * results["grid_import_kw"].to_numpy()
    ) * dt

    export_revenue = np.sum(
        df["sell_price"].to_numpy()
        * results["grid_export_kw"].to_numpy()
    ) * dt

    battery_throughput_cost = np.sum(
        (
            results["charge_kw"].to_numpy()
            + results["discharge_kw"].to_numpy()
        )
        * params["battery_throughput_cost"]
    ) * dt

    curtailment_cost = np.sum(
        results["curtailment_kw"].to_numpy()
        * params["curtailment_cost"]
    ) * dt

    total_cost = (
        grid_purchase_cost
        - export_revenue
        + battery_throughput_cost
        + curtailment_cost
    )

    return {
        "objective_cost": total_cost,
        "grid_purchase_cost": grid_purchase_cost,
        "export_revenue": export_revenue,
        "battery_throughput_cost": battery_throughput_cost,
        "curtailment_cost": curtailment_cost,
    }


# ============================================================
# 6. OPTIONAL METRIC HELPERS
# ============================================================

def sum_optional_column(results, column, dt):

    if column not in results.columns:
        return np.nan

    return float(results[column].sum() * dt)


def max_optional_absolute(results, column):

    if column not in results.columns:
        return np.nan

    return float(results[column].abs().max())


# ============================================================
# 7. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(
    results,
    df,
    params,
    controller_name,
    execution_time_seconds
):

    dt = params["time_step_hours"]

    cost_metrics = calculate_objective_cost(
        results,
        df,
        params
    )

    initial_soc_pct = params["initial_soc"] * 100
    target_soc_pct = params["terminal_soc"] * 100

    soc_values = np.concatenate([
        [initial_soc_pct],
        results["soc_end_pct"].to_numpy(dtype=float)
    ])

    terminal_soc_pct = float(
        results["soc_end_pct"].iloc[-1]
    )

    terminal_error_pp = (
        terminal_soc_pct - target_soc_pct
    )

    # --------------------------------------------------------
    # Energy and power metrics
    # --------------------------------------------------------

    grid_import_kwh = float(
        results["grid_import_kw"].sum() * dt
    )

    grid_export_kwh = float(
        results["grid_export_kw"].sum() * dt
    )

    battery_charge_kwh = float(
        results["charge_kw"].sum() * dt
    )

    battery_discharge_kwh = float(
        results["discharge_kw"].sum() * dt
    )

    battery_throughput_kwh = (
        battery_charge_kwh + battery_discharge_kwh
    )

    pv_curtailment_kwh = float(
        results["curtailment_kw"].sum() * dt
    )

    # --------------------------------------------------------
    # Source-specific charging metrics
    # --------------------------------------------------------

    if "pv_charge_kw" in results.columns:
        pv_charge_kwh = sum_optional_column(
            results, "pv_charge_kw", dt
        )
    elif controller_name == "Original rule-based":
        pv_charge_kwh = battery_charge_kwh
    else:
        pv_charge_kwh = np.nan

    if "grid_charge_kw" in results.columns:
        grid_charge_kwh = sum_optional_column(
            results, "grid_charge_kw", dt
        )
    elif controller_name == "Original rule-based":
        grid_charge_kwh = 0.0
    else:
        grid_charge_kwh = np.nan

    if "battery_export_kw" in results.columns:
        battery_export_kwh = sum_optional_column(
            results, "battery_export_kw", dt
        )
    elif controller_name == "Original rule-based":
        battery_export_kwh = 0.0
    else:
        battery_export_kwh = np.nan

    # --------------------------------------------------------
    # Energy balance residuals
    # --------------------------------------------------------

    max_power_error = max_optional_absolute(
        results,
        "power_balance_residual_kw"
    )

    max_pv_error = max_optional_absolute(
        results,
        "pv_allocation_residual_kw"
    )

    max_battery_energy_error = max_optional_absolute(
        results,
        "battery_energy_residual_kwh"
    )

    # --------------------------------------------------------
    # SOC corridor violations
    # --------------------------------------------------------

    # Retain the combined metric for compatibility.
    max_corridor_violation = max_optional_absolute(
        results,
        "terminal_corridor_violation_kwh"
    )

    # New separate measurements.
    # These are NaN if the controller does not provide them.
    max_lower_corridor_violation = max_optional_absolute(
        results,
        "lower_corridor_violation_kwh"
    )

    max_upper_corridor_violation = max_optional_absolute(
        results,
        "upper_corridor_violation_kwh"
    )

    # --------------------------------------------------------
    # Terminal SOC and physical SOC checks
    # --------------------------------------------------------

    tolerance_pp = 0.01

    terminal_soc_met = (
        abs(terminal_error_pp) <= tolerance_pp
    )

    minimum_soc_limit_pct = (
        params["minimum_soc"] * 100
    )

    maximum_soc_limit_pct = (
        params["maximum_soc"] * 100
    )

    minimum_soc_pct = float(soc_values.min())
    maximum_soc_pct = float(soc_values.max())

    physical_soc_limits_met = (
        minimum_soc_pct >= minimum_soc_limit_pct - tolerance_pp
        and
        maximum_soc_pct <= maximum_soc_limit_pct + tolerance_pp
    )

    # --------------------------------------------------------
    # Final metrics dictionary
    # --------------------------------------------------------

    metrics = {
        "controller": controller_name,

        **cost_metrics,

        "execution_time_seconds": execution_time_seconds,

        "grid_import_kwh": grid_import_kwh,
        "grid_export_kwh": grid_export_kwh,

        "battery_charge_kwh": battery_charge_kwh,
        "battery_discharge_kwh": battery_discharge_kwh,
        "battery_throughput_kwh": battery_throughput_kwh,

        "pv_curtailment_kwh": pv_curtailment_kwh,

        "pv_charge_kwh": pv_charge_kwh,
        "grid_charge_kwh": grid_charge_kwh,
        "battery_export_kwh": battery_export_kwh,

        "minimum_soc_pct": minimum_soc_pct,
        "maximum_soc_pct": maximum_soc_pct,

        "minimum_soc_limit_pct": minimum_soc_limit_pct,
        "maximum_soc_limit_pct": maximum_soc_limit_pct,

        "physical_soc_limits_met": physical_soc_limits_met,

        "initial_soc_pct": initial_soc_pct,
        "terminal_soc_pct": terminal_soc_pct,
        "target_terminal_soc_pct": target_soc_pct,

        "terminal_soc_deviation_pp": abs(terminal_error_pp),
        "terminal_soc_met": terminal_soc_met,

        "maximum_terminal_corridor_violation_kwh":
            max_corridor_violation,

        "maximum_lower_corridor_violation_kwh":
            max_lower_corridor_violation,

        "maximum_upper_corridor_violation_kwh":
            max_upper_corridor_violation,

        "maximum_power_balance_error_kw":
            max_power_error,

        "maximum_pv_allocation_error_kw":
            max_pv_error,

        "maximum_battery_energy_error_kwh":
            max_battery_energy_error,
    }

    return metrics


# ============================================================
# 8. RUN AND VALIDATE ONE CONTROLLER
# ============================================================

def run_controller(
    controller_name,
    controller_function,
    df
):

    print(f"\nRunning {controller_name}...")

    start_time = perf_counter()

    results, summary = controller_function(
        df.copy(),
        PARAMS
    )

    execution_time = perf_counter() - start_time

    results = validate_controller_output(
        results,
        controller_name,
        df
    )

    print(
        f"{controller_name} completed "
        f"in {execution_time:.6f} seconds."
    )

    return results, summary, execution_time


# ============================================================
# 9. MAIN THREE-CONTROLLER BENCHMARK
# ============================================================

def main():

    version = BENCHMARK_VERSION

    print("\n" + "=" * 75)
    print("PV + BATTERY ENERGY MANAGEMENT SYSTEM")
    print("THREE-CONTROLLER BENCHMARK")
    print(f"BENCHMARK VERSION: {version.upper()}")
    print("=" * 75)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\n[1/6] Loading dataset...")

    df = load_data()

    print(f"Dataset rows: {len(df)}")
    print(f"Input columns: {df.columns.tolist()}")

    # --------------------------------------------------------
    # Controller A: MILP
    # --------------------------------------------------------

    print("\n[2/6] Running MILP optimizer...")

    milp_results, milp_summary, milp_time = run_controller(
        "MILP",
        optimize_ems,
        df
    )

    milp_file = (
        RESULT_DIR / f"milp_benchmark_results_{version}.csv"
    )

    milp_results.to_csv(
        milp_file,
        index=False
    )

    # --------------------------------------------------------
    # Controller B: Original rule-based
    # --------------------------------------------------------

    print("\n[3/6] Running original rule-based EMS...")

    rule_results, rule_summary, rule_time = run_controller(
        "Original rule-based",
        run_rule_based_ems,
        df
    )

    rule_file = (
        RESULT_DIR / f"original_rule_based_results_{version}.csv"
    )

    rule_results.to_csv(
        rule_file,
        index=False
    )

    # --------------------------------------------------------
    # Controller C: Terminal-SOC-aware rule-based
    # --------------------------------------------------------

    print("\n[4/6] Running terminal-SOC-aware rule-based EMS...")

    terminal_results, terminal_summary, terminal_time = run_controller(
        "Terminal-SOC-aware rule-based",
        run_terminal_rule_based_ems,
        df
    )

    terminal_file = (
        RESULT_DIR / f"terminal_rule_based_results_{version}.csv"
    )

    terminal_results.to_csv(
        terminal_file,
        index=False
    )

    # --------------------------------------------------------
    # Calculate common metrics
    # --------------------------------------------------------

    print("\n[5/6] Calculating common performance metrics...")

    milp_metrics = calculate_metrics(
        milp_results,
        df,
        PARAMS,
        "MILP",
        milp_time
    )

    rule_metrics = calculate_metrics(
        rule_results,
        df,
        PARAMS,
        "Original rule-based",
        rule_time
    )

    terminal_metrics = calculate_metrics(
        terminal_results,
        df,
        PARAMS,
        "Terminal-SOC-aware rule-based",
        terminal_time
    )

    comparison = pd.DataFrame([
        milp_metrics,
        rule_metrics,
        terminal_metrics
    ])

    # --------------------------------------------------------
    # Cost difference relative to MILP
    # --------------------------------------------------------

    milp_cost = milp_metrics["objective_cost"]

    comparison["cost_difference_vs_milp"] = (
        comparison["objective_cost"] - milp_cost
    )

    if abs(milp_cost) > 1e-12:
        comparison["cost_difference_percent_vs_milp"] = (
            comparison["cost_difference_vs_milp"]
            / abs(milp_cost)
            * 100
        )
    else:
        comparison["cost_difference_percent_vs_milp"] = np.nan

    # --------------------------------------------------------
    # Explicit interpretation labels
    # --------------------------------------------------------

    comparison["terminal_soc_comparable"] = (
        comparison["terminal_soc_met"]
    )

    comparison["cost_comparison_note"] = (
        "Same modeled objective; information and "
        "terminal-SOC conditions must be considered."
    )

    comparison.loc[
        ~comparison["terminal_soc_met"],
        "cost_comparison_note"
    ] = (
        "Terminal SOC not met: cost is not directly "
        "comparable with controllers meeting the target."
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    output_file = (
        RESULT_DIR
        / f"ems_three_controller_comparison_{version}.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # Display main results
    # --------------------------------------------------------

    print("\n[6/6] THREE-CONTROLLER RESULTS")

    display_columns = [
        "controller",
        "objective_cost",
        "execution_time_seconds",
        "grid_import_kwh",
        "grid_export_kwh",
        "battery_charge_kwh",
        "battery_discharge_kwh",
        "battery_throughput_kwh",
        "pv_curtailment_kwh",
        "minimum_soc_pct",
        "maximum_soc_pct",
        "terminal_soc_pct",
        "terminal_soc_deviation_pp",
        "terminal_soc_met",
        "physical_soc_limits_met",
        "maximum_power_balance_error_kw",
        "maximum_lower_corridor_violation_kwh",
        "maximum_upper_corridor_violation_kwh",
        "cost_difference_percent_vs_milp",
    ]

    print("\n" + "=" * 130)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Terminal SOC validation
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("TERMINAL SOC VALIDATION")
    print("=" * 75)

    target_soc = PARAMS["terminal_soc"] * 100

    print(f"Required terminal SOC: {target_soc:.2f}%")

    for _, row in comparison.iterrows():

        print(
            f"\n{row['controller']}: "
            f"{row['terminal_soc_pct']:.2f}%"
        )

        if row["terminal_soc_met"]:
            print("Terminal SOC status: PASS")
        else:
            print("Terminal SOC status: NOT SATISFIED")

        if row["physical_soc_limits_met"]:
            print("Physical SOC limits: PASS")
        else:
            print("Physical SOC limits: VIOLATION")

    # --------------------------------------------------------
    # Energy balance validation
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("ENERGY BALANCE VALIDATION")
    print("=" * 75)

    for _, row in comparison.iterrows():

        print(f"\n{row['controller']}")

        power_error = row["maximum_power_balance_error_kw"]

        if pd.notna(power_error):
            print(
                f"Maximum power balance error: "
                f"{power_error:.10e} kW"
            )
            print(
                "Power balance:",
                "PASS" if power_error <= 1e-5 else "CHECK REQUIRED"
            )

        pv_error = row["maximum_pv_allocation_error_kw"]

        if pd.notna(pv_error):
            print(
                f"Maximum PV allocation error: "
                f"{pv_error:.10e} kW"
            )
            print(
                "PV allocation:",
                "PASS" if pv_error <= 1e-5 else "CHECK REQUIRED"
            )

        battery_error = row[
            "maximum_battery_energy_error_kwh"
        ]

        if pd.notna(battery_error):
            print(
                f"Maximum battery energy error: "
                f"{battery_error:.10e} kWh"
            )
            print(
                "Battery energy:",
                "PASS" if battery_error <= 1e-5 else "CHECK REQUIRED"
            )

    # --------------------------------------------------------
    # Corridor validation
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SOC CORRIDOR VALIDATION")
    print("=" * 75)

    for _, row in comparison.iterrows():

        print(f"\n{row['controller']}")

        lower_violation = row[
            "maximum_lower_corridor_violation_kwh"
        ]

        upper_violation = row[
            "maximum_upper_corridor_violation_kwh"
        ]

        if pd.isna(lower_violation) and pd.isna(upper_violation):
            print(
                "Separate corridor measurements unavailable. "
                "Check terminal controller output columns."
            )
        else:
            print(
                "Maximum lower corridor violation:",
                lower_violation,
                "kWh"
            )

            print(
                "Maximum upper corridor violation:",
                upper_violation,
                "kWh"
            )

    # --------------------------------------------------------
    # Information and fairness reminder
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENTAL COMPARISON NOTES")
    print("=" * 75)

    print(
        "1. MILP uses the optimization horizon and its available "
        "forecast/input information."
    )

    print(
        "2. Both rule-based controllers use causal dispatch logic."
    )

    print(
        "3. The original rule-based controller may finish at a "
        "different SOC."
    )

    print(
        "4. Compare operating costs with terminal SOC and "
        "information differences clearly disclosed."
    )

    print(
        "5. Separate corridor measurements are only available "
        "when the controller explicitly provides the required columns."
    )

    # --------------------------------------------------------
    # Saved files
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FILES SAVED")
    print("=" * 75)

    print(milp_file)
    print(rule_file)
    print(terminal_file)
    print(output_file)

    print("\nThree-controller benchmark completed.")


if __name__ == "__main__":
    main()
