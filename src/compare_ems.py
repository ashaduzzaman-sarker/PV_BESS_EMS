
from pathlib import Path

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS, optimize_ems
from rule_based_ems import run_rule_based_ems


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXPECTED INPUT AND OUTPUT COLUMNS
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
# 3. LOAD AND VALIDATE DATA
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

    # Convert numeric fields explicitly.
    numeric_columns = [
        "hour",
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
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

def validate_controller_output(results, controller_name, df):

    if not isinstance(results, pd.DataFrame):
        raise TypeError(
            f"{controller_name} did not return a pandas DataFrame."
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
            f"{controller_name} is missing output columns: {missing}\n"
            f"Actual output columns: {results.columns.tolist()}"
        )

    results = results.reset_index(drop=True).copy()

    numeric_output_columns = [
        col for col in OUTPUT_COLUMNS
        if col != "hour"
    ]

    for col in numeric_output_columns:
        results[col] = pd.to_numeric(
            results[col],
            errors="raise"
        )

    if not np.isfinite(
        results[numeric_output_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{controller_name} contains non-finite output values."
        )

    # Ensure controller output corresponds to the same input rows.
    if not np.allclose(
        results["pv_kw"].to_numpy(),
        df["pv_kw"].to_numpy()
    ):
        raise ValueError(
            f"{controller_name}: PV input does not match the source data."
        )

    if not np.allclose(
        results["load_kw"].to_numpy(),
        df["load_kw"].to_numpy()
    ):
        raise ValueError(
            f"{controller_name}: load input does not match the source data."
        )

    return results


# ============================================================
# 5. CALCULATE COMMON OBJECTIVE COST
# ============================================================

def calculate_objective_cost(results, df, params):

    dt = params["time_step_hours"]

    # Grid electricity purchase cost.
    grid_purchase_cost = np.sum(
        df["buy_price"].to_numpy()
        * results["grid_import_kw"].to_numpy()
    ) * dt

    # Revenue from electricity exported to the grid.
    export_revenue = np.sum(
        df["sell_price"].to_numpy()
        * results["grid_export_kw"].to_numpy()
    ) * dt

    # Battery throughput penalty.
    battery_throughput_cost = np.sum(
        (
            results["charge_kw"].to_numpy()
            + results["discharge_kw"].to_numpy()
        )
        * params["battery_throughput_cost"]
    ) * dt

    # PV curtailment penalty.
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
# 6. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(
    results,
    df,
    params,
    controller_name
):

    dt = params["time_step_hours"]

    cost_metrics = calculate_objective_cost(
        results,
        df,
        params
    )

    # Include initial SOC when calculating the overall range.
    initial_soc_pct = params["initial_soc"] * 100

    soc_values = np.concatenate([
        [initial_soc_pct],
        results["soc_end_pct"].to_numpy(dtype=float)
    ])

    terminal_soc_pct = float(
        results["soc_end_pct"].iloc[-1]
    )

    target_terminal_soc_pct = (
        params["terminal_soc"] * 100
    )

    # Energy metrics.
    grid_import_kwh = (
        results["grid_import_kw"].sum() * dt
    )

    grid_export_kwh = (
        results["grid_export_kw"].sum() * dt
    )

    battery_charge_kwh = (
        results["charge_kw"].sum() * dt
    )

    battery_discharge_kwh = (
        results["discharge_kw"].sum() * dt
    )

    battery_throughput_kwh = (
        battery_charge_kwh
        + battery_discharge_kwh
    )

    pv_curtailment_kwh = (
        results["curtailment_kw"].sum() * dt
    )

    # Residual checks.
    max_power_balance_residual = (
        results["power_balance_residual_kw"]
        .abs()
        .max()
    )

    max_pv_allocation_residual = (
        results["pv_allocation_residual_kw"]
        .abs()
        .max()
    )

    metrics = {
        "controller": controller_name,

        **cost_metrics,

        "grid_import_kwh": grid_import_kwh,
        "grid_export_kwh": grid_export_kwh,

        "battery_charge_kwh": battery_charge_kwh,
        "battery_discharge_kwh": battery_discharge_kwh,
        "battery_throughput_kwh": battery_throughput_kwh,

        "pv_curtailment_kwh": pv_curtailment_kwh,

        "minimum_soc_pct": float(soc_values.min()),
        "maximum_soc_pct": float(soc_values.max()),

        "terminal_soc_pct": terminal_soc_pct,

        "terminal_soc_error_pp": (
            terminal_soc_pct
            - target_terminal_soc_pct
        ),

        "maximum_power_balance_residual_kw": float(
            max_power_balance_residual
        ),

        "maximum_pv_allocation_residual_kw": float(
            max_pv_allocation_residual
        ),
    }

    return metrics


# ============================================================
# 7. MAIN BENCHMARK
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("PV + BATTERY ENERGY MANAGEMENT SYSTEM")
    print("MILP vs RULE-BASED BENCHMARK")
    print("=" * 65)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\n[1/5] Loading dataset...")

    df = load_data()

    print(f"Dataset rows: {len(df)}")
    print(f"Input columns: {df.columns.tolist()}")

    # --------------------------------------------------------
    # Run MILP
    # --------------------------------------------------------

    print("\n[2/5] Running MILP optimizer...")

    milp_results, milp_summary = optimize_ems(
        df.copy(),
        PARAMS
    )

    milp_results = validate_controller_output(
        milp_results,
        "MILP",
        df
    )

    milp_results.to_csv(
        RESULT_DIR / "milp_benchmark_results.csv",
        index=False
    )

    print("MILP completed.")

    # --------------------------------------------------------
    # Run rule-based controller
    # --------------------------------------------------------

    print("\n[3/5] Running rule-based controller...")

    rule_results, rule_summary = run_rule_based_ems(
        df.copy(),
        PARAMS
    )

    rule_results = validate_controller_output(
        rule_results,
        "Rule-based",
        df
    )

    rule_results.to_csv(
        RESULT_DIR / "rule_based_benchmark_results.csv",
        index=False
    )

    print("Rule-based controller completed.")

    # --------------------------------------------------------
    # Calculate common metrics
    # --------------------------------------------------------

    print("\n[4/5] Calculating benchmark metrics...")

    milp_metrics = calculate_metrics(
        milp_results,
        df,
        PARAMS,
        "MILP"
    )

    rule_metrics = calculate_metrics(
        rule_results,
        df,
        PARAMS,
        "Rule-based"
    )

    comparison = pd.DataFrame([
        milp_metrics,
        rule_metrics
    ])

    # --------------------------------------------------------
    # Calculate cost difference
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
    # Save comparison
    # --------------------------------------------------------

    output_file = (
        RESULT_DIR / "ems_comparison_initial.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n[5/5] Benchmark results")

    print("\n" + "=" * 65)

    display_columns = [
        "controller",
        "objective_cost",
        "grid_import_kwh",
        "grid_export_kwh",
        "battery_charge_kwh",
        "battery_discharge_kwh",
        "battery_throughput_kwh",
        "pv_curtailment_kwh",
        "minimum_soc_pct",
        "maximum_soc_pct",
        "terminal_soc_pct",
        "terminal_soc_error_pp",
        "maximum_power_balance_residual_kw",
        "cost_difference_percent_vs_milp",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Terminal SOC validation
    # --------------------------------------------------------

    target_soc = PARAMS["terminal_soc"] * 100

    print("\n" + "=" * 65)
    print("TERMINAL SOC VALIDATION")
    print("=" * 65)

    print(f"Required terminal SOC: {target_soc:.2f}%")

    for _, row in comparison.iterrows():

        error = row["terminal_soc_error_pp"]

        print(
            f"{row['controller']}: "
            f"{row['terminal_soc_pct']:.2f}% "
            f"(error: {error:+.2f} percentage points)"
        )

        if abs(error) <= 0.01:
            print("Status: PASS")
        else:
            print("Status: NOT SATISFIED")

    # --------------------------------------------------------
    # Residual validation
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("POWER BALANCE VALIDATION")
    print("=" * 65)

    for _, row in comparison.iterrows():

        residual = row[
            "maximum_power_balance_residual_kw"
        ]

        print(
            f"{row['controller']}: "
            f"{residual:.10f} kW maximum residual"
        )

        if residual <= 1e-5:
            print("Status: PASS")
        else:
            print("Status: CHECK REQUIRED")

    # --------------------------------------------------------
    # Saved files
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FILES SAVED")
    print("=" * 65)

    print(
        RESULT_DIR / "milp_benchmark_results.csv"
    )

    print(
        RESULT_DIR / "rule_based_benchmark_results.csv"
    )

    print(output_file)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
