
from pathlib import Path
import itertools
import time

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


# ============================================================
# STAGE 4.17B — MULTI-SCENARIO BATTERY RESERVE ROBUSTNESS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_417"
OUTPUT_DIR = ROOT / "results" / "stage_417"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 12
TERMINAL_PENALTY = 0.25
TOL = 1e-5

SCENARIO_COUNT = 20
MINIMUM_SOC_CASES = [0.20, 0.30, 0.40]

BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 41701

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

METRICS = [
    "realized_operating_cost",
    "grid_import_kwh",
    "grid_export_kwh",
    "battery_throughput_kwh",
    "curtailment_kwh",
    "hours_at_minimum_soc",
    "minimum_observed_soc_pct",
    "maximum_observed_soc_pct",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def max_abs(values):
    return float(
        np.max(np.abs(np.asarray(values, dtype=float)))
    )


def save_progress(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_scenario(scenario_id):

    path = INPUT_DIR / f"scenario_{scenario_id:02d}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing scenario: {path}")

    df = pd.read_csv(path)

    missing = [
        col for col in REQUIRED_INPUTS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Scenario {scenario_id}: missing inputs {missing}"
        )

    for col in REQUIRED_INPUTS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    values = df[REQUIRED_INPUTS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Scenario {scenario_id}: non-finite input values"
        )

    if len(df) != 168:
        raise ValueError(
            f"Scenario {scenario_id}: expected 168 rows, "
            f"found {len(df)}"
        )

    if not np.array_equal(
        df["hour"].to_numpy(dtype=int),
        np.arange(168)
    ):
        raise ValueError(
            f"Scenario {scenario_id}: hour sequence is incorrect"
        )

    if df["day"].nunique() != 7:
        raise ValueError(
            f"Scenario {scenario_id}: expected seven days"
        )

    if not np.array_equal(
        df["day"].to_numpy(dtype=int),
        np.repeat(np.arange(1, 8), 24)
    ):
        raise ValueError(
            f"Scenario {scenario_id}: day sequence is incorrect"
        )

    if (df[["pv_kw", "load_kw", "pv_forecast_kw",
            "load_forecast_kw"]] < 0).any().any():
        raise ValueError(
            f"Scenario {scenario_id}: negative PV or load"
        )

    return df


# ============================================================
# MPC OUTPUT VALIDATION
# ============================================================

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

    if "mpc_solver_status" in result.columns:
        statuses = result["mpc_solver_status"].astype(str)

        if not (statuses == "Optimal").all():
            errors.append("One or more MPC solver statuses are not Optimal")

    soc_start = result["soc_start_pct"].to_numpy(dtype=float)
    soc_end = result["soc_end_pct"].to_numpy(dtype=float)

    soc = np.concatenate([soc_start, soc_end])

    min_soc = params["minimum_soc"] * 100
    max_soc = params["maximum_soc"] * 100

    if soc.min() < min_soc - TOL:
        errors.append("Minimum SOC violation")

    if soc.max() > max_soc + TOL:
        errors.append("Maximum SOC violation")

    initial_soc = params["initial_soc"] * 100

    if abs(soc_start[0] - initial_soc) > 0.01:
        errors.append("Initial SOC mismatch")

    continuity_error = max_abs(
        soc_start[1:] - soc_end[:-1]
    )

    if continuity_error > 0.01:
        errors.append(
            f"SOC continuity violation: {continuity_error:.8f}%"
        )

    # Battery dispatch limits
    for col in ["charge_kw", "discharge_kw"]:
        if result[col].min() < -TOL:
            errors.append(f"Negative {col}")

    if result["charge_kw"].max() > params["max_charge_kw"] + TOL:
        errors.append("Battery charging limit exceeded")

    if result["discharge_kw"].max() > params["max_discharge_kw"] + TOL:
        errors.append("Battery discharging limit exceeded")

    # Grid limits
    for col in ["grid_import_kw", "grid_export_kw"]:
        if result[col].min() < -TOL:
            errors.append(f"Negative {col}")

    if result["grid_import_kw"].max() > params["grid_import_limit_kw"] + TOL:
        errors.append("Grid import limit exceeded")

    if result["grid_export_kw"].max() > params["grid_export_limit_kw"] + TOL:
        errors.append("Grid export limit exceeded")

    # Curtailment must be nonnegative
    if result["curtailment_kw"].min() < -TOL:
        errors.append("Negative PV curtailment")

    # No simultaneous battery charging/discharging
    simultaneous_battery = (
        (result["charge_kw"] > TOL)
        & (result["discharge_kw"] > TOL)
    )

    if simultaneous_battery.any():
        errors.append("Simultaneous battery charging/discharging")

    # No simultaneous grid import/export
    simultaneous_grid = (
        (result["grid_import_kw"] > TOL)
        & (result["grid_export_kw"] > TOL)
    )

    if simultaneous_grid.any():
        errors.append("Simultaneous grid import/export")

    # Battery-to-grid export prohibited
    for col in ["battery_to_grid_kw", "battery_export_kw"]:
        if col in result.columns:
            if max_abs(result[col]) > TOL:
                errors.append("Battery-to-grid export detected")

    # Energy and power balance residuals
    residuals = {
        "power balance": "power_balance_residual_kw",
        "PV allocation": "pv_allocation_residual_kw",
        "battery energy": "battery_energy_residual_kwh",
    }

    for label, column in residuals.items():
        if max_abs(result[column]) > TOL:
            errors.append(f"{label} residual exceeds tolerance")

    # Final terminal SOC
    terminal_soc = float(soc_end[-1])
    target_soc = params["terminal_soc"] * 100

    if abs(terminal_soc - target_soc) > 0.01:
        errors.append(
            f"Final SOC target not met: {terminal_soc:.6f}%"
        )

    return errors


# ============================================================
# REALIZED COST CALCULATION
# ============================================================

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


# ============================================================
# ONE EXPERIMENT
# ============================================================

def run_case(df, scenario_id, minimum_soc):

    params = dict(PARAMS)
    params["minimum_soc"] = minimum_soc

    policy = f"minimum_soc_{int(minimum_soc * 100)}"
    case_name = f"scenario_{scenario_id:02d}"

    case_dir = OUTPUT_DIR / case_name / policy
    case_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "-" * 65)
    print(f"Scenario {scenario_id:02d}/20 | {policy}")
    print("-" * 65)

    start = time.perf_counter()

    try:
        result, optimizer_summary = run_mpc_ems(
            df,
            params,
            horizon=HORIZON,
            terminal_penalty=TERMINAL_PENALTY,
            diagnostic_label=f"{case_name}_{policy}",
        )
    except Exception as exc:
        runtime = time.perf_counter() - start

        failure = {
            "scenario_id": scenario_id,
            "minimum_soc_setting_pct": minimum_soc * 100,
            "validation_pass": False,
            "runtime_seconds": runtime,
            "validation_errors": f"MPC execution error: {exc}",
        }

        return None, failure

    runtime = time.perf_counter() - start

    errors = validate_results(df, result, params)

    # Save dispatch with the original input and forecast information.
    dispatch = result.copy()

    for col in [
        "hour", "day", "hour_of_day",
        "pv_kw", "load_kw",
        "buy_price", "sell_price",
        "pv_forecast_kw", "load_forecast_kw",
        "buy_price_forecast", "sell_price_forecast",
    ]:
        dispatch[col] = df[col].to_numpy()

    dispatch["scenario_id"] = scenario_id
    dispatch["minimum_soc_setting_pct"] = minimum_soc * 100

    dispatch.to_csv(case_dir / "dispatch.csv", index=False)

    # Realized costs use actual tariffs, not tariff forecasts.
    cost_data = calculate_cost_components(df, result, params)
    cost_data.to_csv(case_dir / "hourly_cost.csv", index=False)

    # Daily operational summary
    daily = (
        cost_data.groupby("day")
        .agg(
            purchase_cost=("purchase_cost", "sum"),
            export_revenue=("export_revenue", "sum"),
            throughput_cost=("throughput_cost", "sum"),
            curtailment_cost=("curtailment_cost", "sum"),
            realized_operating_cost=("realized_operating_cost", "sum"),
            grid_import_kwh=("grid_import_kwh", "sum"),
            grid_export_kwh=("grid_export_kwh", "sum"),
            battery_throughput_kwh=("battery_throughput_kwh", "sum"),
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
                result["soc_end_pct"].iloc[(day - 1) * 24:day * 24]
                <= minimum_soc * 100 + 0.01
            ).sum()
        )
        for day in range(1, 8)
    ]

    daily.to_csv(case_dir / "daily_summary.csv", index=False)

    total_cost = float(
        cost_data["realized_operating_cost"].sum()
    )

    summary = {
        "scenario_id": scenario_id,
        "policy": policy,
        "minimum_soc_setting_pct": minimum_soc * 100,
        "data_status": "SYNTHETIC_EXPERIMENTAL",
        "time_steps": len(df),
        "days": int(df["day"].nunique()),
        "horizon_hours": HORIZON,
        "terminal_penalty": TERMINAL_PENALTY,
        "runtime_seconds": runtime,
        "initial_soc_pct": float(result["soc_start_pct"].iloc[0]),
        "final_soc_pct": float(result["soc_end_pct"].iloc[-1]),
        "realized_operating_cost": total_cost,
        "grid_import_kwh": float(cost_data["grid_import_kwh"].sum()),
        "grid_export_kwh": float(cost_data["grid_export_kwh"].sum()),
        "battery_throughput_kwh": float(
            cost_data["battery_throughput_kwh"].sum()
        ),
        "curtailment_kwh": float(cost_data["curtailment_kwh"].sum()),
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
        "mpc_objective_cost": optimizer_summary.get("objective_cost", np.nan),
        "validation_pass": len(errors) == 0,
        "validation_errors": "; ".join(errors),
    }

    pd.DataFrame([summary]).to_csv(
        case_dir / "summary.csv",
        index=False,
    )

    print(f"Runtime: {runtime:.2f} seconds")
    print(f"Realized cost: ${total_cost:.6f}")
    print(f"Grid import: {summary['grid_import_kwh']:.3f} kWh")
    print(f"Grid export: {summary['grid_export_kwh']:.3f} kWh")
    print(
        "Battery throughput: "
        f"{summary['battery_throughput_kwh']:.3f} kWh"
    )
    print(
        "SOC range: "
        f"{summary['minimum_observed_soc_pct']:.3f}% - "
        f"{summary['maximum_observed_soc_pct']:.3f}%"
    )

    if errors:
        print("VALIDATION FAILED:")
        for error in errors:
            print("-", error)
    else:
        print("VALIDATION PASSED")

    print(f"Saved: {case_dir}")

    return summary, {
        "scenario_id": scenario_id,
        "minimum_soc_setting_pct": minimum_soc * 100,
        "validation_pass": len(errors) == 0,
        "runtime_seconds": runtime,
        "validation_errors": "; ".join(errors),
    }


# ============================================================
# PAIRED STATISTICAL ANALYSIS
# ============================================================

def perform_paired_analysis(all_runs):

    if len(all_runs) != SCENARIO_COUNT * len(MINIMUM_SOC_CASES):
        raise RuntimeError(
            "Cannot perform final analysis: expected 60 completed runs."
        )

    if not all(all_runs["validation_pass"]):
        raise RuntimeError(
            "Cannot compare policies: at least one run failed validation."
        )

    # Descriptive policy-level statistics
    policy_stats = (
        all_runs.groupby("minimum_soc_setting_pct")[METRICS]
        .agg(["mean", "std", "median", "min", "max"])
    )

    policy_stats.columns = [
        f"{metric}_{stat}"
        for metric, stat in policy_stats.columns
    ]

    policy_stats = policy_stats.reset_index()

    policy_stats.to_csv(
        OUTPUT_DIR / "policy_statistics.csv",
        index=False,
    )

    # One row per scenario, with paired differences.
    paired = all_runs.pivot(
        index="scenario_id",
        columns="minimum_soc_setting_pct",
        values=METRICS,
    )

    paired_rows = []

    comparisons = [
        (30.0, 20.0),
        (40.0, 20.0),
        (40.0, 30.0),
    ]

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    for higher, lower in comparisons:

        for metric in METRICS:

            low_values = paired[(metric, lower)].to_numpy(dtype=float)
            high_values = paired[(metric, higher)].to_numpy(dtype=float)

            differences = high_values - low_values

            # Paired bootstrap confidence interval for the mean difference.
            bootstrap_means = np.empty(BOOTSTRAP_ITERATIONS)

            for b in range(BOOTSTRAP_ITERATIONS):
                sample = rng.choice(
                    differences,
                    size=len(differences),
                    replace=True,
                )
                bootstrap_means[b] = sample.mean()

            ci_low, ci_high = np.percentile(
                bootstrap_means,
                [2.5, 97.5],
            )

            if metric == "realized_operating_cost":
                percent_changes = (
                    (high_values - low_values)
                    / np.maximum(np.abs(low_values), 1e-12)
                ) * 100

                mean_percent_change = float(percent_changes.mean())
            else:
                mean_percent_change = np.nan

            paired_rows.append({
                "comparison": f"{higher:.0f}%_vs_{lower:.0f}%",
                "metric": metric,
                "number_of_pairs": len(differences),
                "mean_difference": float(differences.mean()),
                "median_difference": float(np.median(differences)),
                "std_difference": float(differences.std(ddof=1)),
                "minimum_difference": float(differences.min()),
                "maximum_difference": float(differences.max()),
                "bootstrap_95ci_lower": float(ci_low),
                "bootstrap_95ci_upper": float(ci_high),
                "scenarios_higher_policy_worse": int(
                    (differences > 1e-9).sum()
                ),
                "scenarios_higher_policy_better": int(
                    (differences < -1e-9).sum()
                ),
                "scenarios_equal": int(
                    (np.abs(differences) <= 1e-9).sum()
                ),
                "mean_paired_cost_percent_change": mean_percent_change,
            })

    paired_statistics = pd.DataFrame(paired_rows)

    paired_statistics.to_csv(
        OUTPUT_DIR / "paired_comparison_statistics.csv",
        index=False,
    )

    # Detailed paired scenario differences for each metric.
    detailed_rows = []

    for scenario_id in range(1, SCENARIO_COUNT + 1):

        row = {"scenario_id": scenario_id}

        for metric in METRICS:

            value_20 = float(paired.loc[scenario_id, (metric, 20.0)])
            value_30 = float(paired.loc[scenario_id, (metric, 30.0)])
            value_40 = float(paired.loc[scenario_id, (metric, 40.0)])

            row[f"{metric}_20pct"] = value_20
            row[f"{metric}_30pct"] = value_30
            row[f"{metric}_40pct"] = value_40

            row[f"{metric}_30_minus_20"] = value_30 - value_20
            row[f"{metric}_40_minus_20"] = value_40 - value_20
            row[f"{metric}_40_minus_30"] = value_40 - value_30

        detailed_rows.append(row)

    pd.DataFrame(detailed_rows).to_csv(
        OUTPUT_DIR / "paired_scenario_differences.csv",
        index=False,
    )

    return policy_stats, paired_statistics


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("STAGE 4.17B — MULTI-SCENARIO RESERVE ROBUSTNESS")
    print("=" * 70)

    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Scenarios: {SCENARIO_COUNT}")
    print(f"Minimum SOC cases: {MINIMUM_SOC_CASES}")
    print(f"Total planned runs: {SCENARIO_COUNT * len(MINIMUM_SOC_CASES)}")
    print(f"MPC horizon: {HORIZON} hours")
    print(f"Terminal penalty: {TERMINAL_PENALTY}")

    all_summaries = []
    validation_reports = []

    total_start = time.perf_counter()

    for scenario_id in range(1, SCENARIO_COUNT + 1):

        print("\n" + "#" * 70)
        print(f"SCENARIO {scenario_id:02d}/{SCENARIO_COUNT}")
        print("#" * 70)

        df = load_scenario(scenario_id)

        for minimum_soc in MINIMUM_SOC_CASES:

            summary, validation = run_case(
                df,
                scenario_id,
                minimum_soc,
            )

            validation_reports.append(validation)

            save_progress(
                validation_reports,
                OUTPUT_DIR / "validation_report.csv",
            )

            if summary is None:
                print("\nEXPERIMENT STOPPED: MPC execution error.")
                print(validation["validation_errors"])
                raise RuntimeError(
                    "A run failed. Inspect the validation report and "
                    "MPC diagnostic files before continuing."
                )

            all_summaries.append(summary)

            save_progress(
                all_summaries,
                OUTPUT_DIR / "all_runs_summary.csv",
            )

            if not summary["validation_pass"]:
                print("\nEXPERIMENT STOPPED: validation failure.")
                raise RuntimeError(
                    "A run failed validation. Do not compare incomplete "
                    "or invalid experiments."
                )

            print(
                f"Progress: {len(all_summaries)}/60 runs completed"
            )

    total_runtime = time.perf_counter() - total_start

    all_runs = pd.DataFrame(all_summaries)

    all_runs.to_csv(
        OUTPUT_DIR / "all_runs_summary.csv",
        index=False,
    )

    validation_df = pd.DataFrame(validation_reports)

    validation_df.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False,
    )

    policy_stats, paired_stats = perform_paired_analysis(all_runs)

    print("\n" + "=" * 70)
    print("STAGE 4.17B — POLICY SUMMARY")
    print("=" * 70)

    display_columns = [
        "minimum_soc_setting_pct",
        "realized_operating_cost_mean",
        "realized_operating_cost_std",
        "grid_import_kwh_mean",
        "grid_export_kwh_mean",
        "battery_throughput_kwh_mean",
        "hours_at_minimum_soc_mean",
    ]

    print(
        policy_stats[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("PAIRED COST COMPARISONS")
    print("=" * 70)

    cost_stats = paired_stats[
        paired_stats["metric"] == "realized_operating_cost"
    ]

    print(
        cost_stats[
            [
                "comparison",
                "number_of_pairs",
                "mean_difference",
                "bootstrap_95ci_lower",
                "bootstrap_95ci_upper",
                "scenarios_higher_policy_worse",
                "scenarios_higher_policy_better",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)

    print(f"Completed runs: {len(all_runs)}/60")
    print(f"Passed runs: {int(all_runs['validation_pass'].sum())}/60")
    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"Average runtime per run: {all_runs['runtime_seconds'].mean():.2f} seconds")

    print("\nSaved outputs:")
    for filename in [
        "all_runs_summary.csv",
        "validation_report.csv",
        "policy_statistics.csv",
        "paired_comparison_statistics.csv",
        "paired_scenario_differences.csv",
    ]:
        print(OUTPUT_DIR / filename)

    print("\nSTAGE 4.17B COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
