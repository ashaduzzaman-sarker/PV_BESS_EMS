from pathlib import Path

import numpy as np
import pandas as pd
import pulp


# ============================================================
# PV-BESS-GRID EMS v1.0
# Deterministic mixed-integer linear optimization
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)


# ----------------------------
# 1. System parameters
# ----------------------------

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

    # Numeric data validation
    for col in ["pv_kw", "load_kw", "buy_price", "sell_price"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"{col} must be numeric.")

        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{col} contains non-finite values.")

    if (df["pv_kw"] < 0).any():
        raise ValueError("PV power cannot be negative.")

    if (df["load_kw"] < 0).any():
        raise ValueError("Load power cannot be negative.")

    if (df["buy_price"] < 0).any():
        raise ValueError("Negative purchase price not supported.")

    if (df["sell_price"] < 0).any():
        raise ValueError("Negative export price not supported.")

    # Battery parameter validation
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
        p["minimum_soc"]
        <= p["initial_soc"]
        <= p["maximum_soc"]
    ):
        raise ValueError("Initial SOC outside operating limits.")

    if not (
        p["minimum_soc"]
        <= p["terminal_soc"]
        <= p["maximum_soc"]
    ):
        raise ValueError("Terminal SOC outside operating limits.")

    for key in [
        "max_charge_kw",
        "max_discharge_kw",
        "grid_import_limit_kw",
        "grid_export_limit_kw"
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

    if capacity <= 0 or dt <= 0:
        raise ValueError("Battery capacity and timestep must be positive.")

    # ----------------------------
    # 2. Optimization problem
    # ----------------------------

    model = pulp.LpProblem(
        "PV_BESS_Energy_Management",
        pulp.LpMinimize
    )

    # ----------------------------
    # 3. Decision variables
    # ----------------------------

    pv_used = pulp.LpVariable.dicts(
        "PV_used", range(T), lowBound=0
    )

    curtailment = pulp.LpVariable.dicts(
        "Curtailment", range(T), lowBound=0
    )

    charge = pulp.LpVariable.dicts(
        "Charge", range(T), lowBound=0,
        upBound=p["max_charge_kw"]
    )

    discharge = pulp.LpVariable.dicts(
        "Discharge", range(T), lowBound=0,
        upBound=p["max_discharge_kw"]
    )

    grid_import = pulp.LpVariable.dicts(
        "Grid_import", range(T), lowBound=0,
        upBound=p["grid_import_limit_kw"]
    )

    grid_export = pulp.LpVariable.dicts(
        "Grid_export", range(T), lowBound=0,
        upBound=p["grid_export_limit_kw"]
    )

    energy = pulp.LpVariable.dicts(
        "Battery_energy",
        range(T + 1),
        lowBound=0,
        upBound=capacity
    )

    # Binary operating modes
    battery_mode = pulp.LpVariable.dicts(
        "Battery_mode",
        range(T),
        cat=pulp.LpBinary
    )

    grid_mode = pulp.LpVariable.dicts(
        "Grid_mode",
        range(T),
        cat=pulp.LpBinary
    )

    # ----------------------------
    # 4. Initial energy
    # ----------------------------

    model += (
        energy[0] ==
        p["initial_soc"] * capacity
    )

    # ----------------------------
    # 5. Objective function
    # ----------------------------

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

    # ----------------------------
    # 6. Operating constraints
    # ----------------------------

    for t in range(T):

        pv_available = float(df.loc[t, "pv_kw"])
        load = float(df.loc[t, "load_kw"])

        # PV allocation
        model += (
            pv_used[t] + curtailment[t]
            == pv_available
        )

        # AC-side power balance
        model += (
            pv_used[t]
            + discharge[t]
            + grid_import[t]
            ==
            load
            + charge[t]
            + grid_export[t]
        )

        # Battery energy dynamics
        model += (
            energy[t + 1]
            ==
            energy[t]
            + dt * (
                p["charge_efficiency"] * charge[t]
                - discharge[t] /
                p["discharge_efficiency"]
            )
        )

        # Battery SOC constraints
        model += (
            energy[t + 1]
            >= p["minimum_soc"] * capacity
        )

        model += (
            energy[t + 1]
            <= p["maximum_soc"] * capacity
        )

        # Prevent simultaneous charge/discharge
        model += (
            charge[t]
            <= battery_mode[t] * p["max_charge_kw"]
        )

        model += (
            discharge[t]
            <= (1 - battery_mode[t])
            * p["max_discharge_kw"]
        )

        # Prevent simultaneous import/export
        model += (
            grid_import[t]
            <= grid_mode[t]
            * p["grid_import_limit_kw"]
        )

        model += (
            grid_export[t]
            <= (1 - grid_mode[t])
            * p["grid_export_limit_kw"]
        )

    # ----------------------------
    # 7. Terminal SOC condition
    # ----------------------------

    model += (
        energy[T] ==
        p["terminal_soc"] * capacity
    )

    # ----------------------------
    # 8. Solve
    # ----------------------------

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

    # ----------------------------
    # 9. Extract results
    # ----------------------------

    rows = []

    for t in range(T):

        rows.append({
            "hour": df.loc[t, "hour"],
            "pv_kw": df.loc[t, "pv_kw"],
            "load_kw": df.loc[t, "load_kw"],

            "pv_used_kw": pulp.value(pv_used[t]),
            "curtailment_kw": pulp.value(curtailment[t]),

            "charge_kw": pulp.value(charge[t]),
            "discharge_kw": pulp.value(discharge[t]),

            "grid_import_kw": pulp.value(grid_import[t]),
            "grid_export_kw": pulp.value(grid_export[t]),

            "soc_start_pct":
                100 * pulp.value(energy[t]) / capacity,

            "soc_end_pct":
                100 * pulp.value(energy[t + 1]) / capacity,
        })

    results = pd.DataFrame(rows)

    # ----------------------------
    # 10. Independent validation
    # ----------------------------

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

    tolerance = 1e-5

    if results["power_balance_residual_kw"].abs().max() > tolerance:
        raise AssertionError("Power balance validation failed.")

    if results["pv_allocation_residual_kw"].abs().max() > tolerance:
        raise AssertionError("PV allocation validation failed.")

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

    # ----------------------------
    # 11. Summary
    # ----------------------------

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

        "pv_curtailment_kwh":
            results["curtailment_kw"].sum() * dt,

        "minimum_soc_pct":
            results["soc_end_pct"].min(),

        "maximum_soc_pct":
            results["soc_end_pct"].max(),

        "terminal_soc_pct":
            results["soc_end_pct"].iloc[-1],

        "maximum_power_balance_error_kw":
            results["power_balance_residual_kw"].abs().max(),
    }

    return results, summary


if __name__ == "__main__":

    data = pd.read_csv(DATA_FILE)

    results, summary = optimize_ems(data, PARAMS)

    output_file = RESULT_DIR / "ems_results_v1.csv"
    results.to_csv(output_file, index=False)

    summary_file = RESULT_DIR / "ems_summary_v1.csv"
    pd.DataFrame([summary]).to_csv(
        summary_file, index=False
    )

    print("\n===== EMS OPTIMIZATION SUMMARY =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {output_file}")
