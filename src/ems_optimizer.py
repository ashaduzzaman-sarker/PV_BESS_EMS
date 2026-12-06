
from pathlib import Path

import numpy as np
import pandas as pd
import pulp


# ============================================================
# PV-BESS-GRID EMS v1.1
# Deterministic MILP with no battery-to-grid export
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


PARAMS = {
    "battery_capacity_kwh": 20.0,
    "initial_soc": 0.50,
    "minimum_soc": 0.20,
    "maximum_soc": 0.90,
    "terminal_soc": 0.50,

    "max_charge_kw": 5.0,
    "max_discharge_kw": 5.0,

    "charge_efficiency": 0.95,
    "discharge_efficiency": 0.95,

    "grid_import_limit_kw": 15.0,
    "grid_export_limit_kw": 10.0,

    "battery_throughput_cost": 0.005,
    "curtailment_cost": 0.001,

    "time_step_hours": 1.0,
}


def validate_inputs(df, p):
    required = [
        "hour", "pv_kw", "load_kw",
        "buy_price", "sell_price"
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df[required].isnull().any().any():
        raise ValueError("Input contains missing values.")

    for col in required:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} must be numeric.")

        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{col} contains non-finite values.")

    for col in ["pv_kw", "load_kw"]:
        if (df[col] < 0).any():
            raise ValueError(f"{col} cannot be negative.")

    for col in ["buy_price", "sell_price"]:
        if (df[col] < 0).any():
            raise ValueError(f"{col} cannot be negative.")

    capacity = p["battery_capacity_kwh"]
    dt = p["time_step_hours"]

    if capacity <= 0 or dt <= 0:
        raise ValueError("Capacity and timestep must be positive.")

    for key in [
        "minimum_soc", "maximum_soc",
        "initial_soc", "terminal_soc"
    ]:
        if not 0 <= p[key] <= 1:
            raise ValueError(f"{key} must be between 0 and 1.")

    if p["minimum_soc"] >= p["maximum_soc"]:
        raise ValueError("Invalid SOC operating range.")

    if not (
        p["minimum_soc"] <= p["initial_soc"] <= p["maximum_soc"]
    ):
        raise ValueError("Initial SOC outside operating limits.")

    if not (
        p["minimum_soc"] <= p["terminal_soc"] <= p["maximum_soc"]
    ):
        raise ValueError("Terminal SOC outside operating limits.")

    for key in [
        "max_charge_kw", "max_discharge_kw",
        "grid_import_limit_kw", "grid_export_limit_kw"
    ]:
        if p[key] < 0:
            raise ValueError(f"{key} cannot be negative.")

    for key in ["charge_efficiency", "discharge_efficiency"]:
        if not 0 < p[key] <= 1:
            raise ValueError(f"Invalid {key}.")

    for key in ["battery_throughput_cost", "curtailment_cost"]:
        if p[key] < 0:
            raise ValueError(f"{key} cannot be negative.")


def optimize_ems(df, p):
    validate_inputs(df, p)

    df = df.reset_index(drop=True)
    T = len(df)

    dt = p["time_step_hours"]
    capacity = p["battery_capacity_kwh"]

    model = pulp.LpProblem(
        "PV_BESS_EMS_No_Battery_Export",
        pulp.LpMinimize
    )

    # --------------------------------------------------------
    # Decision variables: explicit energy-flow allocation
    # --------------------------------------------------------

    pv_to_load = pulp.LpVariable.dicts(
        "PV_to_load", range(T), lowBound=0
    )
    pv_to_charge = pulp.LpVariable.dicts(
        "PV_to_charge", range(T), lowBound=0
    )
    pv_to_export = pulp.LpVariable.dicts(
        "PV_to_export", range(T), lowBound=0
    )
    curtailment = pulp.LpVariable.dicts(
        "PV_curtailment", range(T), lowBound=0
    )

    grid_to_load = pulp.LpVariable.dicts(
        "Grid_to_load", range(T), lowBound=0
    )
    grid_to_charge = pulp.LpVariable.dicts(
        "Grid_to_charge", range(T), lowBound=0
    )

    battery_to_load = pulp.LpVariable.dicts(
        "Battery_to_load", range(T), lowBound=0
    )

    energy = pulp.LpVariable.dicts(
        "Battery_energy",
        range(T + 1),
        lowBound=0,
        upBound=capacity
    )

    battery_mode = pulp.LpVariable.dicts(
        "Battery_mode", range(T), cat=pulp.LpBinary
    )
    grid_mode = pulp.LpVariable.dicts(
        "Grid_mode", range(T), cat=pulp.LpBinary
    )

    # --------------------------------------------------------
    # Aggregate flows used by the common EMS interface
    # --------------------------------------------------------

    charge = {
        t: pv_to_charge[t] + grid_to_charge[t]
        for t in range(T)
    }

    discharge = {
        t: battery_to_load[t]
        for t in range(T)
    }

    grid_import = {
        t: grid_to_load[t] + grid_to_charge[t]
        for t in range(T)
    }

    grid_export = {
        t: pv_to_export[t]
        for t in range(T)
    }

    pv_used = {
        t: pv_to_load[t] + pv_to_charge[t] + pv_to_export[t]
        for t in range(T)
    }

    # Initial battery energy
    model += (
        energy[0] == p["initial_soc"] * capacity
    )

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    total_cost = []

    for t in range(T):
        buy = float(df.loc[t, "buy_price"])
        sell = float(df.loc[t, "sell_price"])

        cost = dt * (
            buy * grid_import[t]
            - sell * grid_export[t]
            + p["battery_throughput_cost"]
            * (charge[t] + discharge[t])
            + p["curtailment_cost"] * curtailment[t]
        )

        total_cost.append(cost)

    model += pulp.lpSum(total_cost)

    # --------------------------------------------------------
    # Operating constraints
    # --------------------------------------------------------

    for t in range(T):
        pv_available = float(df.loc[t, "pv_kw"])
        load = float(df.loc[t, "load_kw"])

        # Allocate all available PV
        model += (
            pv_to_load[t]
            + pv_to_charge[t]
            + pv_to_export[t]
            + curtailment[t]
            == pv_available
        )

        # Local load must be served by PV, battery or grid
        model += (
            pv_to_load[t]
            + battery_to_load[t]
            + grid_to_load[t]
            == load
        )

        # Battery energy dynamics
        model += (
            energy[t + 1]
            == energy[t]
            + dt * (
                p["charge_efficiency"] * charge[t]
                - discharge[t] / p["discharge_efficiency"]
            )
        )

        # Physical SOC limits
        model += (
            energy[t + 1]
            >= p["minimum_soc"] * capacity
        )
        model += (
            energy[t + 1]
            <= p["maximum_soc"] * capacity
        )

        # Battery charge/discharge power limits
        model += (
            charge[t]
            <= battery_mode[t] * p["max_charge_kw"]
        )
        model += (
            discharge[t]
            <= (1 - battery_mode[t]) * p["max_discharge_kw"]
        )

        # Grid import/export power limits
        model += (
            grid_import[t]
            <= grid_mode[t] * p["grid_import_limit_kw"]
        )
        model += (
            grid_export[t]
            <= (1 - grid_mode[t]) * p["grid_export_limit_kw"]
        )

        # Explicitly limit PV export to available PV.
        # Battery discharge is allocated only to local load
        # through battery_to_load; no battery export variable exists.
        model += (
            pv_to_export[t] <= pv_available
        )

    # Required terminal SOC
    model += (
        energy[T] == p["terminal_soc"] * capacity
    )

    # --------------------------------------------------------
    # Solve
    # --------------------------------------------------------

    solver = pulp.PULP_CBC_CMD(
        msg=True,
        timeLimit=120
    )
    model.solve(solver)

    status = pulp.LpStatus[model.status]

    if status != "Optimal":
        raise RuntimeError(
            f"Optimization did not reach optimality: {status}"
        )

    # --------------------------------------------------------
    # Extract results
    # --------------------------------------------------------

    rows = []

    for t in range(T):
        charge_value = pulp.value(charge[t])
        discharge_value = pulp.value(discharge[t])

        rows.append({
            "hour": df.loc[t, "hour"],
            "pv_kw": df.loc[t, "pv_kw"],
            "load_kw": df.loc[t, "load_kw"],

            "pv_used_kw": pulp.value(pv_used[t]),
            "curtailment_kw": pulp.value(curtailment[t]),

            "charge_kw": charge_value,
            "discharge_kw": discharge_value,

            "grid_import_kw": pulp.value(grid_import[t]),
            "grid_export_kw": pulp.value(grid_export[t]),

            "pv_to_load_kw": pulp.value(pv_to_load[t]),
            "pv_charge_kw": pulp.value(pv_to_charge[t]),
            "pv_export_kw": pulp.value(pv_to_export[t]),

            "grid_to_load_kw": pulp.value(grid_to_load[t]),
            "grid_charge_kw": pulp.value(grid_to_charge[t]),

            "battery_to_load_kw": pulp.value(battery_to_load[t]),
            "battery_export_kw": 0.0,

            "soc_start_pct":
                100 * pulp.value(energy[t]) / capacity,
            "soc_end_pct":
                100 * pulp.value(energy[t + 1]) / capacity,

            "battery_energy_start_kwh": pulp.value(energy[t]),
            "battery_energy_end_kwh": pulp.value(energy[t + 1]),
        })

    results = pd.DataFrame(rows)

    # --------------------------------------------------------
    # Independent validation
    # --------------------------------------------------------

    results["power_balance_residual_kw"] = (
        results["pv_used_kw"]
        + results["discharge_kw"]
        + results["grid_import_kw"]
        - results["load_kw"]
        - results["charge_kw"]
        - results["grid_export_kw"]
    )

    results["pv_allocation_residual_kw"] = (
        results["pv_kw"]
        - results["pv_used_kw"]
        - results["curtailment_kw"]
    )

    results["battery_energy_residual_kwh"] = (
        results["battery_energy_end_kwh"]
        - results["battery_energy_start_kwh"]
        - dt * (
            p["charge_efficiency"] * results["charge_kw"]
            - results["discharge_kw"] / p["discharge_efficiency"]
        )
    )

    # Local-load allocation check
    results["local_load_residual_kw"] = (
        results["pv_to_load_kw"]
        + results["battery_to_load_kw"]
        + results["grid_to_load_kw"]
        - results["load_kw"]
    )

    tolerance = 1e-5

    checks = {
        "power balance":
            results["power_balance_residual_kw"].abs().max(),
        "PV allocation":
            results["pv_allocation_residual_kw"].abs().max(),
        "battery energy":
            results["battery_energy_residual_kwh"].abs().max(),
        "local load allocation":
            results["local_load_residual_kw"].abs().max(),
    }

    for name, error in checks.items():
        if error > tolerance:
            raise AssertionError(
                f"{name} validation failed: {error}"
            )

    if (results["battery_export_kw"].abs() > tolerance).any():
        raise AssertionError("Battery-to-grid export detected.")

    if (
        results["soc_end_pct"].min()
        < 100 * p["minimum_soc"] - tolerance
    ):
        raise AssertionError("Minimum SOC constraint violated.")

    if (
        results["soc_end_pct"].max()
        > 100 * p["maximum_soc"] + tolerance
    ):
        raise AssertionError("Maximum SOC constraint violated.")

    if abs(
        results["soc_end_pct"].iloc[-1]
        - 100 * p["terminal_soc"]
    ) > 0.01:
        raise AssertionError("Terminal SOC constraint not satisfied.")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {
        "solver_status": status,
        "objective_cost": pulp.value(model.objective),

        "grid_import_kwh":
            results["grid_import_kw"].sum() * dt,
        "grid_export_kwh":
            results["grid_export_kw"].sum() * dt,

        "battery_charge_kwh":
            results["charge_kw"].sum() * dt,
        "battery_discharge_kwh":
            results["discharge_kw"].sum() * dt,
        "battery_throughput_kwh":
            (results["charge_kw"].sum()
             + results["discharge_kw"].sum()) * dt,

        "pv_charge_kwh":
            results["pv_charge_kw"].sum() * dt,
        "grid_charge_kwh":
            results["grid_charge_kw"].sum() * dt,

        "battery_export_kwh":
            results["battery_export_kw"].sum() * dt,

        "pv_curtailment_kwh":
            results["curtailment_kw"].sum() * dt,

        "minimum_soc_pct": results["soc_end_pct"].min(),
        "maximum_soc_pct": results["soc_end_pct"].max(),
        "terminal_soc_pct": results["soc_end_pct"].iloc[-1],

        "maximum_power_balance_error_kw":
            results["power_balance_residual_kw"].abs().max(),
        "maximum_pv_allocation_error_kw":
            results["pv_allocation_residual_kw"].abs().max(),
        "maximum_battery_energy_error_kwh":
            results["battery_energy_residual_kwh"].abs().max(),
        "maximum_local_load_error_kw":
            results["local_load_residual_kw"].abs().max(),
    }

    return results, summary


if __name__ == "__main__":
    data = pd.read_csv(DATA_FILE)

    results, summary = optimize_ems(data, PARAMS)

    output_file = RESULT_DIR / "ems_results_v1_1.csv"
    results.to_csv(output_file, index=False)

    summary_file = RESULT_DIR / "ems_summary_v1_1.csv"
    pd.DataFrame([summary]).to_csv(summary_file, index=False)

    print("\n===== EMS OPTIMIZATION SUMMARY =====")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {output_file}")
    print(f"Summary saved to: {summary_file}")
