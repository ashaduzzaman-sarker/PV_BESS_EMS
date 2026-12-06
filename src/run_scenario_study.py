
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS, optimize_ems
from rule_based_ems import run_rule_based_ems
from rule_based_ems_terminal import run_terminal_rule_based_ems

from compare_ems import (
    calculate_metrics,
    validate_controller_output,
)


# ============================================================
# STAGE 4.11
# SIX-SCENARIO PV-BESS EMS VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
SCENARIO_DIR = BASE_DIR / "data" / "scenarios"
RESULT_DIR = BASE_DIR / "results" / "scenario_study_v1"

SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Synthetic peak-price multipliers.
# These are sensitivity assumptions, NOT actual tariffs.
PRICE_MULTIPLIERS = {
    0: 0.90,
    1: 0.90,
    2: 0.90,
    3: 0.90,
    4: 0.90,
    5: 0.90,
    6: 0.90,
    7: 1.00,
    8: 1.00,
    9: 1.00,
    10: 1.00,
    11: 1.00,
    12: 1.00,
    13: 1.00,
    14: 1.00,
    15: 1.00,
    16: 1.00,
    17: 1.50,
    18: 1.50,
    19: 1.50,
    20: 1.50,
    21: 1.00,
    22: 1.00,
    23: 1.00,
}


# ============================================================
# 1. LOAD ORIGINAL PROFILE
# ============================================================

def load_base_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required = [
        "hour",
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing input columns: {missing}"
        )

    if len(df) != 24:
        raise ValueError(
            f"Expected 24 hourly rows; received {len(df)}."
        )

    if df[required].isnull().any().any():
        raise ValueError("Input contains missing values.")

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[required].to_numpy(dtype=float)
    ).all():
        raise ValueError("Input contains non-finite values.")

    if df["hour"].tolist() != list(range(24)):
        raise ValueError(
            "Expected consecutive hourly values from 0 to 23."
        )

    if (df["pv_kw"] < 0).any():
        raise ValueError("PV generation cannot be negative.")

    if (df["load_kw"] < 0).any():
        raise ValueError("Load cannot be negative.")

    if (df["buy_price"] < 0).any():
        raise ValueError("Buy price cannot be negative.")

    if (df["sell_price"] < 0).any():
        raise ValueError("Sell price cannot be negative.")

    return df.reset_index(drop=True)


# ============================================================
# 2. CREATE SCENARIOS
# ============================================================

def apply_price_variation(df, peak_multiplier=True):

    result = df.copy()

    if peak_multiplier:
        factors = result["hour"].map(
            PRICE_MULTIPLIERS
        ).astype(float)

        result["buy_price"] *= factors
        result["sell_price"] *= factors

    return result


def create_scenarios(base):

    scenarios = {}

    # A: Original base profile
    scenarios["A_base"] = base.copy()

    # B: Low solar availability
    low_solar = base.copy()
    low_solar["pv_kw"] *= 0.60
    scenarios["B_low_solar"] = low_solar

    # C: High demand
    high_demand = base.copy()
    high_demand["load_kw"] *= 1.20
    scenarios["C_high_demand"] = high_demand

    # D: High solar availability
    high_solar = base.copy()
    high_solar["pv_kw"] *= 1.30
    scenarios["D_high_solar"] = high_solar

    # E: Time-varying synthetic electricity prices
    price_variation = apply_price_variation(
        base,
        peak_multiplier=True
    )
    scenarios["E_price_variation"] = price_variation

    # F: Combined stress
    combined = base.copy()
    combined["pv_kw"] *= 0.60
    combined["load_kw"] *= 1.20

    combined = apply_price_variation(
        combined,
        peak_multiplier=True
    )

    scenarios["F_combined_stress"] = combined

    return scenarios


# ============================================================
# 3. SAVE SCENARIO INPUTS
# ============================================================

def save_scenarios(scenarios):

    for name, df in scenarios.items():

        output_file = (
            SCENARIO_DIR / f"{name}.csv"
        )

        df.to_csv(
            output_file,
            index=False
        )

        print(f"Saved scenario: {output_file}")


# ============================================================
# 4. RUN ONE CONTROLLER
# ============================================================

def run_one_controller(
    scenario_name,
    controller_name,
    controller_function,
    df,
):

    print(
        f"  Running {controller_name}..."
    )

    start = perf_counter()

    results, controller_summary = controller_function(
        df.copy(),
        PARAMS
    )

    elapsed = perf_counter() - start

    results = validate_controller_output(
        results,
        controller_name,
        df
    )

    metrics = calculate_metrics(
        results,
        df,
        PARAMS,
        controller_name,
        elapsed
    )

    metrics["scenario"] = scenario_name

    return results, metrics, controller_summary


# ============================================================
# 5. RUN ALL SCENARIOS
# ============================================================

def main():

    print("=" * 75)
    print("STAGE 4.11: MULTI-SCENARIO EMS VALIDATION")
    print("=" * 75)

    base = load_base_data()

    print("\nBASE PROFILE")
    print(f"Rows: {len(base)}")
    print(
        f"PV energy: {base['pv_kw'].sum():.3f} kWh"
    )
    print(
        f"Load energy: {base['load_kw'].sum():.3f} kWh"
    )

    scenarios = create_scenarios(base)

    print("\nSaving scenario inputs...")
    save_scenarios(scenarios)

    controllers = [
        (
            "MILP",
            optimize_ems,
        ),
        (
            "Original rule-based",
            run_rule_based_ems,
        ),
        (
            "Terminal-SOC-aware rule-based",
            run_terminal_rule_based_ems,
        ),
    ]

    all_metrics = []

    print("\n" + "=" * 75)
    print("RUNNING SCENARIO EXPERIMENTS")
    print("=" * 75)

    for scenario_name, scenario_df in scenarios.items():

        print("\n" + "-" * 75)
        print(f"SCENARIO: {scenario_name}")
        print("-" * 75)

        scenario_results_dir = (
            RESULT_DIR / scenario_name
        )

        scenario_results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for controller_name, controller_function in controllers:

            results, metrics, summary = run_one_controller(
                scenario_name,
                controller_name,
                controller_function,
                scenario_df,
            )

            safe_name = (
                controller_name.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            output_file = (
                scenario_results_dir
                / f"{safe_name}_results.csv"
            )

            results.to_csv(
                output_file,
                index=False
            )

            all_metrics.append(metrics)

            print(
                f"    Objective cost: "
                f"{metrics['objective_cost']:.6f}"
            )

            print(
                f"    Terminal SOC: "
                f"{metrics['terminal_soc_pct']:.2f}%"
            )

            print(
                f"    Terminal SOC met: "
                f"{metrics['terminal_soc_met']}"
            )

            print(
                f"    Physical SOC limits met: "
                f"{metrics['physical_soc_limits_met']}"
            )

    # --------------------------------------------------------
    # Consolidate results
    # --------------------------------------------------------

    comparison = pd.DataFrame(all_metrics)

    # Cost difference relative to MILP within each scenario
    comparison["cost_difference_vs_milp"] = np.nan
    comparison["cost_difference_percent_vs_milp"] = np.nan

    for scenario_name in scenarios:

        mask = comparison["scenario"] == scenario_name

        subset = comparison.loc[mask]

        milp_rows = subset[
            subset["controller"] == "MILP"
        ]

        if milp_rows.empty:
            continue

        milp_cost = float(
            milp_rows["objective_cost"].iloc[0]
        )

        comparison.loc[
            mask,
            "cost_difference_vs_milp"
        ] = (
            comparison.loc[mask, "objective_cost"]
            - milp_cost
        )

        if abs(milp_cost) > 1e-12:

            comparison.loc[
                mask,
                "cost_difference_percent_vs_milp"
            ] = (
                comparison.loc[mask, "cost_difference_vs_milp"]
                / abs(milp_cost)
                * 100
            )

    # Terminal SOC comparability flag
    comparison["terminal_soc_comparable"] = (
        comparison["terminal_soc_met"]
    )

    comparison["scenario_data_type"] = (
        "Synthetic sensitivity scenario based on supplied 24-hour profile"
    )

    comparison.loc[
        comparison["scenario"] == "A_base",
        "scenario_data_type"
    ] = "Original supplied 24-hour profile"

    # Save consolidated results
    output_file = (
        RESULT_DIR / "six_scenario_comparison.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    # Scenario input summary
    scenario_summary = []

    for name, df in scenarios.items():

        scenario_summary.append({
            "scenario": name,
            "pv_energy_kwh": df["pv_kw"].sum(),
            "load_energy_kwh": df["load_kw"].sum(),
            "peak_pv_kw": df["pv_kw"].max(),
            "peak_load_kw": df["load_kw"].max(),
            "minimum_buy_price": df["buy_price"].min(),
            "maximum_buy_price": df["buy_price"].max(),
            "minimum_sell_price": df["sell_price"].min(),
            "maximum_sell_price": df["sell_price"].max(),
        })

    scenario_summary_df = pd.DataFrame(
        scenario_summary
    )

    scenario_summary_file = (
        RESULT_DIR / "scenario_input_summary.csv"
    )

    scenario_summary_df.to_csv(
        scenario_summary_file,
        index=False
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    display_columns = [
        "scenario",
        "controller",
        "objective_cost",
        "grid_import_kwh",
        "grid_export_kwh",
        "battery_throughput_kwh",
        "pv_curtailment_kwh",
        "terminal_soc_pct",
        "terminal_soc_met",
        "physical_soc_limits_met",
        "execution_time_seconds",
        "cost_difference_percent_vs_milp",
    ]

    print("\n" + "=" * 150)
    print("SIX-SCENARIO RESULTS")
    print("=" * 150)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    print("\n" + "=" * 75)
    print("SCENARIO INPUT SUMMARY")
    print("=" * 75)

    print(
        scenario_summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\n" + "=" * 75)
    print("STAGE 4.11 COMPLETED")
    print("=" * 75)

    print(f"\nComparison: {output_file}")
    print(f"Input summary: {scenario_summary_file}")


if __name__ == "__main__":
    main()
