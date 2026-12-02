from pathlib import Path

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS, validate_inputs


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "sample_24h.csv"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# RULE-BASED EMS
# ============================================================

def run_rule_based_ems(df, p):
    """
    Causal PV-first rule-based energy management controller.

    Dispatch priority:
        1. PV supplies load.
        2. Surplus PV charges battery.
        3. Remaining surplus is exported.
        4. Excess surplus is curtailed.
        5. During deficits, battery discharges.
        6. Remaining deficit is supplied by grid import.

    Limitations:
        - No grid charging.
        - No terminal SOC constraint.
        - No load shedding.
        - No future information is used.
    """

    validate_inputs(df, p)

    df = df.copy().reset_index(drop=True)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    T = len(df)
    dt = float(p["time_step_hours"])

    capacity = float(p["battery_capacity_kwh"])

    min_energy = float(p["minimum_soc"]) * capacity
    max_energy = float(p["maximum_soc"]) * capacity

    energy = float(p["initial_soc"]) * capacity

    tolerance = 1e-9
    validation_tolerance = 1e-5

    rows = []

    # --------------------------------------------------------
    # Sequential dispatch
    # --------------------------------------------------------

    for t in range(T):

        pv = float(df.loc[t, "pv_kw"])
        load = float(df.loc[t, "load_kw"])

        buy = float(df.loc[t, "buy_price"])
        sell = float(df.loc[t, "sell_price"])

        energy_start = energy

        pv_used = 0.0
        curtailment = 0.0

        charge = 0.0
        discharge = 0.0

        grid_import = 0.0
        grid_export = 0.0

        # ----------------------------------------------------
        # Step 1: PV supplies load first
        # ----------------------------------------------------

        pv_to_load = min(pv, load)

        pv_used = pv_to_load

        surplus = max(0.0, pv - pv_to_load)
        deficit = max(0.0, load - pv_to_load)

        # ----------------------------------------------------
        # Step 2: Surplus PV
        # ----------------------------------------------------

        if surplus > tolerance:

            available_charge_power = (
                max_energy - energy
            ) / (
                float(p["charge_efficiency"]) * dt
            )

            charge = min(
                surplus,
                float(p["max_charge_kw"]),
                max(0.0, available_charge_power)
            )

            remaining_surplus = max(
                0.0,
                surplus - charge
            )

            grid_export = min(
                remaining_surplus,
                float(p["grid_export_limit_kw"])
            )

            curtailment = max(
                0.0,
                remaining_surplus - grid_export
            )

            pv_used = pv - curtailment

        # ----------------------------------------------------
        # Step 3: PV deficit
        # ----------------------------------------------------

        elif deficit > tolerance:

            available_discharge_power = (
                (energy - min_energy)
                * float(p["discharge_efficiency"])
                / dt
            )

            discharge = min(
                deficit,
                float(p["max_discharge_kw"]),
                max(0.0, available_discharge_power)
            )

            remaining_deficit = max(
                0.0,
                deficit - discharge
            )

            grid_import = min(
                remaining_deficit,
                float(p["grid_import_limit_kw"])
            )

            unserved_power = max(
                0.0,
                remaining_deficit - grid_import
            )

            if unserved_power > validation_tolerance:
                raise RuntimeError(
                    f"Insufficient supply at timestep {t}. "
                    f"Unserved load: {unserved_power:.6f} kW."
                )

            pv_used = pv

        # ----------------------------------------------------
        # Step 4: Battery energy update
        # ----------------------------------------------------

        energy = energy + dt * (
            float(p["charge_efficiency"]) * charge
            -
            discharge / float(p["discharge_efficiency"])
        )

        # Protect against tiny floating-point errors.
        if energy < min_energy - validation_tolerance:
            raise AssertionError("Battery minimum energy violated.")

        if energy > max_energy + validation_tolerance:
            raise AssertionError("Battery maximum energy violated.")

        energy = min(max(energy, min_energy), max_energy)

        # ----------------------------------------------------
        # Step 5: SOC calculation
        # ----------------------------------------------------

        soc_start = 100.0 * energy_start / capacity
        soc_end = 100.0 * energy / capacity

        rows.append({
            "hour": df.loc[t, "hour"],

            "pv_kw": pv,
            "load_kw": load,

            "pv_used_kw": pv_used,
            "curtailment_kw": curtailment,

            "charge_kw": charge,
            "discharge_kw": discharge,

            "grid_import_kw": grid_import,
            "grid_export_kw": grid_export,

            "energy_start_kwh": energy_start,
            "energy_end_kwh": energy,

            "soc_start_pct": soc_start,
            "soc_end_pct": soc_end,

            "buy_price": buy,
            "sell_price": sell
        })

    results = pd.DataFrame(rows)

    # ========================================================
    # INDEPENDENT VALIDATION
    # ========================================================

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
        results["energy_end_kwh"]
        - results["energy_start_kwh"]
        -
        dt * (
            float(p["charge_efficiency"]) * results["charge_kw"]
            -
            results["discharge_kw"]
            / float(p["discharge_efficiency"])
        )
    )

    checks = {
        "power_balance":
            results["power_balance_residual_kw"].abs().max(),

        "pv_allocation":
            results["pv_allocation_residual_kw"].abs().max(),

        "battery_energy_balance":
            results["battery_energy_residual_kwh"].abs().max()
    }

    for name, error in checks.items():
        if not np.isfinite(error) or error > validation_tolerance:
            raise AssertionError(
                f"{name} validation failed. Maximum error: {error}"
            )

    if results["soc_end_pct"].min() < (
        100 * float(p["minimum_soc"]) - validation_tolerance
    ):
        raise AssertionError("Minimum SOC violated.")

    if results["soc_end_pct"].max() > (
        100 * float(p["maximum_soc"]) + validation_tolerance
    ):
        raise AssertionError("Maximum SOC violated.")

    # ========================================================
    # COST CALCULATION
    # ========================================================

    total_cost = dt * (
        (
            results["buy_price"]
            * results["grid_import_kw"]
        ).sum()
        -
        (
            results["sell_price"]
            * results["grid_export_kw"]
        ).sum()
        +
        float(p["battery_throughput_cost"])
        * (
            results["charge_kw"].sum()
            + results["discharge_kw"].sum()
        )
        +
        float(p["curtailment_cost"])
        * results["curtailment_kw"].sum()
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    initial_soc_pct = 100.0 * float(p["initial_soc"])
    terminal_soc_pct = float(results["soc_end_pct"].iloc[-1])

    summary = {
        "controller": "Rule-based EMS",

        "objective_cost": float(total_cost),

        "grid_import_kwh":
            float(results["grid_import_kw"].sum() * dt),

        "grid_export_kwh":
            float(results["grid_export_kw"].sum() * dt),

        "battery_charge_kwh":
            float(results["charge_kw"].sum() * dt),

        "battery_discharge_kwh":
            float(results["discharge_kw"].sum() * dt),

        "battery_throughput_kwh":
            float(
                (
                    results["charge_kw"].sum()
                    + results["discharge_kw"].sum()
                ) * dt
            ),

        "pv_curtailment_kwh":
            float(results["curtailment_kw"].sum() * dt),

        "minimum_soc_pct":
            float(min(initial_soc_pct, results["soc_end_pct"].min())),

        "maximum_soc_pct":
            float(max(initial_soc_pct, results["soc_end_pct"].max())),

        "initial_soc_pct": initial_soc_pct,

        "terminal_soc_pct": terminal_soc_pct,

        "terminal_soc_deviation_pp":
            terminal_soc_pct - 100.0 * float(p["terminal_soc"]),

        "maximum_power_balance_error_kw":
            float(checks["power_balance"]),

        "maximum_pv_allocation_error_kw":
            float(checks["pv_allocation"]),

        "maximum_battery_energy_error_kwh":
            float(checks["battery_energy_balance"])
    }

    return results, summary


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {DATA_FILE}"
        )

    if DATA_FILE.stat().st_size == 0:
        raise ValueError("Input CSV is empty.")

    data = pd.read_csv(DATA_FILE)

    results, summary = run_rule_based_ems(
        data,
        PARAMS.copy()
    )

    output_file = RESULT_DIR / "rule_based_results_v1.csv"

    summary_file = RESULT_DIR / "rule_based_summary_v1.csv"

    results.to_csv(output_file, index=False)

    pd.DataFrame([summary]).to_csv(
        summary_file,
        index=False
    )

    print("\n===== RULE-BASED EMS SUMMARY =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved to: {output_file}")
    print(f"Summary saved to: {summary_file}")
