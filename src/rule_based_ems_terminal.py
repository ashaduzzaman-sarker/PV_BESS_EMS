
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
# TERMINAL-SOC-AWARE RULE-BASED EMS
# ============================================================

def run_terminal_rule_based_ems(df, p):

    """
    Terminal-SOC-aware causal rule-based EMS.

    Dispatch priorities:
        1. PV supplies local load.
        2. PV surplus charges the battery when appropriate.
        3. Remaining PV surplus is exported.
        4. Remaining PV is curtailed if export capacity is insufficient.
        5. Battery discharges to support local load deficits.
        6. Grid import supplies remaining deficits.
        7. Grid charging restores the terminal SOC trajectory.

    Terminal policy:
        A linearly narrowing SOC reference corridor is used.
        The lower boundary protects the planned SOC trajectory.
        The upper boundary guides charging but is not enforced
        through unnecessary battery-to-grid export.

    Battery-to-grid export is disabled.
    """

    validate_inputs(df, p)

    df = df.copy().reset_index(drop=True)

    if df.empty:
        raise ValueError("Input dataset is empty.")

    # --------------------------------------------------------
    # 1. System parameters
    # --------------------------------------------------------

    T = len(df)
    dt = float(p["time_step_hours"])

    capacity = float(p["battery_capacity_kwh"])

    eta_ch = float(p["charge_efficiency"])
    eta_dis = float(p["discharge_efficiency"])

    max_charge = float(p["max_charge_kw"])
    max_discharge = float(p["max_discharge_kw"])

    grid_import_limit = float(p["grid_import_limit_kw"])
    grid_export_limit = float(p["grid_export_limit_kw"])

    min_energy = float(p["minimum_soc"]) * capacity
    max_energy = float(p["maximum_soc"]) * capacity

    initial_energy = float(p["initial_soc"]) * capacity
    terminal_energy = float(p["terminal_soc"]) * capacity

    energy = initial_energy

    tolerance = 1e-9
    validation_tolerance = 1e-5

    rows = []

    # --------------------------------------------------------
    # 2. Sequential dispatch
    # --------------------------------------------------------

    for t in range(T):

        pv = float(df.loc[t, "pv_kw"])
        load = float(df.loc[t, "load_kw"])

        buy = float(df.loc[t, "buy_price"])
        sell = float(df.loc[t, "sell_price"])

        energy_start = energy

        # ----------------------------------------------------
        # 2.1 Calculate terminal SOC corridor
        # ----------------------------------------------------

        progress = (t + 1) / T

        lower_target = (
            min_energy
            + progress * (terminal_energy - min_energy)
        )

        upper_target = (
            max_energy
            + progress * (terminal_energy - max_energy)
        )

        lower_target = max(
            min_energy,
            min(lower_target, max_energy)
        )

        upper_target = max(
            lower_target,
            min(upper_target, max_energy)
        )

        # ----------------------------------------------------
        # 2.2 Initialize dispatch variables
        # ----------------------------------------------------

        pv_to_load = min(pv, load)

        surplus = max(0.0, pv - pv_to_load)
        deficit = max(0.0, load - pv_to_load)

        pv_charge = 0.0
        grid_charge = 0.0

        charge = 0.0
        discharge = 0.0

        pv_export = 0.0
        battery_export = 0.0

        grid_import = 0.0
        grid_export = 0.0

        curtailment = 0.0

        # ----------------------------------------------------
        # 2.3 PV surplus dispatch
        # ----------------------------------------------------

        if surplus > tolerance:

            corridor_charge_limit = max(
                0.0,
                (upper_target - energy_start) / (eta_ch * dt)
            )

            battery_capacity_charge_limit = max(
                0.0,
                (max_energy - energy_start) / (eta_ch * dt)
            )

            pv_charge = min(
                surplus,
                max_charge,
                corridor_charge_limit,
                battery_capacity_charge_limit
            )

            energy_after_pv_charge = (
                energy_start + eta_ch * pv_charge * dt
            )

            remaining_surplus = max(
                0.0,
                surplus - pv_charge
            )

            # Grid charging is considered only if PV charging
            # cannot reach the lower SOC reference.
            if energy_after_pv_charge < lower_target - tolerance:

                required_grid_charge = (
                    (lower_target - energy_after_pv_charge)
                    / (eta_ch * dt)
                )

                grid_charge = min(
                    required_grid_charge,
                    max(0.0, max_charge - pv_charge),
                    grid_import_limit
                )

            charge = pv_charge + grid_charge
            grid_import = grid_charge

            # Avoid simultaneous grid import and export.
            if grid_charge > tolerance:

                pv_export = 0.0
                curtailment = remaining_surplus

            else:

                pv_export = min(
                    remaining_surplus,
                    grid_export_limit
                )

                curtailment = max(
                    0.0,
                    remaining_surplus - pv_export
                )

            grid_export = pv_export

        # ----------------------------------------------------
        # 2.4 PV deficit or exact PV-load balance
        # ----------------------------------------------------

        else:

            discharge_available = max(
                0.0,
                (energy_start - lower_target) * eta_dis / dt
            )

            discharge_available = min(
                discharge_available,
                max_discharge
            )

            # Battery discharge supports local load only.
            discharge = min(
                deficit,
                discharge_available
            )

            discharge = min(
                discharge,
                max_discharge
            )

            remaining_deficit = max(
                0.0,
                deficit - discharge
            )

            # If grid capacity is insufficient, additional
            # battery discharge may be necessary.
            if remaining_deficit > grid_import_limit:

                required_for_grid_limit = (
                    deficit - grid_import_limit
                )

                discharge_available_to_min = max(
                    0.0,
                    (energy_start - min_energy) * eta_dis / dt
                )

                discharge = min(
                    max_discharge,
                    discharge_available_to_min,
                    max(
                        discharge,
                        required_for_grid_limit
                    )
                )

                remaining_deficit = max(
                    0.0,
                    deficit - discharge
                )

            if remaining_deficit > grid_import_limit + validation_tolerance:

                raise RuntimeError(
                    f"Insufficient supply at timestep {t}. "
                    f"Remaining unserved load: "
                    f"{remaining_deficit - grid_import_limit:.6f} kW."
                )

            grid_import_for_load = remaining_deficit

            energy_after_discharge = (
                energy_start - discharge * dt / eta_dis
            )

            # Grid charging is allowed only when the battery
            # is not discharging in this timestep.
            if (
                discharge <= tolerance
                and energy_after_discharge < lower_target - tolerance
            ):

                required_grid_charge = (
                    (lower_target - energy_after_discharge)
                    / (eta_ch * dt)
                )

                available_grid_headroom = max(
                    0.0,
                    grid_import_limit - grid_import_for_load
                )

                grid_charge = min(
                    required_grid_charge,
                    max_charge,
                    available_grid_headroom
                )

            charge = grid_charge

            grid_import = (
                grid_import_for_load + grid_charge
            )

            # Battery-to-grid export is disabled.
            battery_export = 0.0
            grid_export = 0.0

        # ----------------------------------------------------
        # 2.5 Update battery energy
        # ----------------------------------------------------

        energy = energy_start + dt * (
            eta_ch * charge
            - discharge / eta_dis
        )

        if energy < min_energy - validation_tolerance:

            raise AssertionError(
                f"Minimum battery energy violated at timestep {t}."
            )

        if energy > max_energy + validation_tolerance:

            raise AssertionError(
                f"Maximum battery energy violated at timestep {t}."
            )

        # Correct only tiny floating-point deviations.
        energy = min(
            max(energy, min_energy),
            max_energy
        )

        # ----------------------------------------------------
        # 2.6 Calculate PV usage and SOC
        # ----------------------------------------------------

        pv_used = pv - curtailment

        soc_start = 100.0 * energy_start / capacity
        soc_end = 100.0 * energy / capacity

        # ----------------------------------------------------
        # 2.7 Separate corridor violation calculations
        # ----------------------------------------------------

        lower_corridor_violation = max(
            0.0,
            lower_target - energy
        )

        upper_corridor_violation = max(
            0.0,
            energy - upper_target
        )

        combined_corridor_violation = (
            lower_corridor_violation
            + upper_corridor_violation
        )

        # ----------------------------------------------------
        # 2.8 Record timestep results
        # ----------------------------------------------------

        rows.append({

            "hour": df.loc[t, "hour"],

            "pv_kw": pv,
            "load_kw": load,

            "pv_used_kw": pv_used,
            "curtailment_kw": curtailment,

            "pv_charge_kw": pv_charge,
            "grid_charge_kw": grid_charge,

            "charge_kw": charge,
            "discharge_kw": discharge,

            "pv_export_kw": pv_export,
            "battery_export_kw": battery_export,

            "grid_import_kw": grid_import,
            "grid_export_kw": grid_export,

            "energy_start_kwh": energy_start,
            "energy_end_kwh": energy,

            "soc_start_pct": soc_start,
            "soc_end_pct": soc_end,

            "terminal_soc_lower_bound_pct": (
                100.0 * lower_target / capacity
            ),

            "terminal_soc_upper_bound_pct": (
                100.0 * upper_target / capacity
            ),

            "lower_corridor_violation_kwh": (
                lower_corridor_violation
            ),

            "upper_corridor_violation_kwh": (
                upper_corridor_violation
            ),

            "terminal_corridor_violation_kwh": (
                combined_corridor_violation
            ),

            "buy_price": buy,
            "sell_price": sell
        })

    results = pd.DataFrame(rows)

    # ========================================================
    # 3. INDEPENDENT VALIDATION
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
        - dt * (
            eta_ch * results["charge_kw"]
            - results["discharge_kw"] / eta_dis
        )
    )

    results["grid_mode_violation_kw"] = np.minimum(
        results["grid_import_kw"],
        results["grid_export_kw"]
    )

    results["battery_mode_violation_kw"] = np.minimum(
        results["charge_kw"],
        results["discharge_kw"]
    )

    checks = {

        "power_balance":
            results["power_balance_residual_kw"].abs().max(),

        "pv_allocation":
            results["pv_allocation_residual_kw"].abs().max(),

        "battery_energy_balance":
            results["battery_energy_residual_kwh"].abs().max(),

        "grid_mode":
            results["grid_mode_violation_kw"].max(),

        "battery_mode":
            results["battery_mode_violation_kw"].max()
    }

    for name, error in checks.items():

        if not np.isfinite(error) or error > validation_tolerance:

            raise AssertionError(
                f"{name} validation failed. "
                f"Maximum error: {error}"
            )

    if (
        results["soc_end_pct"].min()
        < 100 * float(p["minimum_soc"]) - validation_tolerance
    ):

        raise AssertionError("Minimum SOC constraint violated.")

    if (
        results["soc_end_pct"].max()
        > 100 * float(p["maximum_soc"]) + validation_tolerance
    ):

        raise AssertionError("Maximum SOC constraint violated.")

    # ========================================================
    # 4. OBJECTIVE COST
    # ========================================================

    grid_purchase_cost = (
        results["buy_price"]
        * results["grid_import_kw"]
    ).sum() * dt

    export_revenue = (
        results["sell_price"]
        * results["grid_export_kw"]
    ).sum() * dt

    battery_throughput_cost = (
        float(p["battery_throughput_cost"])
        * (
            results["charge_kw"].sum()
            + results["discharge_kw"].sum()
        )
        * dt
    )

    curtailment_cost = (
        float(p["curtailment_cost"])
        * results["curtailment_kw"].sum()
        * dt
    )

    total_cost = (
        grid_purchase_cost
        - export_revenue
        + battery_throughput_cost
        + curtailment_cost
    )

    # ========================================================
    # 5. SUMMARY
    # ========================================================

    initial_soc_pct = 100.0 * float(p["initial_soc"])

    terminal_soc_pct = float(
        results["soc_end_pct"].iloc[-1]
    )

    target_soc_pct = 100.0 * float(p["terminal_soc"])

    terminal_deviation = (
        terminal_soc_pct - target_soc_pct
    )

    terminal_soc_met = (
        abs(terminal_deviation) <= 0.01
    )

    summary = {

        "controller": "Terminal-SOC-aware rule-based EMS v2",

        "objective_cost": float(total_cost),

        "grid_purchase_cost": float(grid_purchase_cost),
        "export_revenue": float(export_revenue),

        "battery_throughput_cost": float(
            battery_throughput_cost
        ),

        "curtailment_cost": float(curtailment_cost),

        "grid_import_kwh": float(
            results["grid_import_kw"].sum() * dt
        ),

        "grid_export_kwh": float(
            results["grid_export_kw"].sum() * dt
        ),

        "battery_charge_kwh": float(
            results["charge_kw"].sum() * dt
        ),

        "battery_discharge_kwh": float(
            results["discharge_kw"].sum() * dt
        ),

        "battery_throughput_kwh": float(
            (
                results["charge_kw"].sum()
                + results["discharge_kw"].sum()
            ) * dt
        ),

        "pv_curtailment_kwh": float(
            results["curtailment_kw"].sum() * dt
        ),

        "grid_charge_kwh": float(
            results["grid_charge_kw"].sum() * dt
        ),

        "pv_charge_kwh": float(
            results["pv_charge_kw"].sum() * dt
        ),

        "battery_export_kwh": float(
            results["battery_export_kw"].sum() * dt
        ),

        "minimum_soc_pct": float(
            min(
                initial_soc_pct,
                results["soc_end_pct"].min()
            )
        ),

        "maximum_soc_pct": float(
            max(
                initial_soc_pct,
                results["soc_end_pct"].max()
            )
        ),

        "initial_soc_pct": initial_soc_pct,

        "terminal_soc_pct": terminal_soc_pct,

        "target_terminal_soc_pct": target_soc_pct,

        "terminal_soc_deviation_pp": float(
            terminal_deviation
        ),

        "terminal_soc_met": bool(terminal_soc_met),

        # Separate corridor diagnostics
        "maximum_lower_corridor_violation_kwh": float(
            results["lower_corridor_violation_kwh"].max()
        ),

        "maximum_upper_corridor_violation_kwh": float(
            results["upper_corridor_violation_kwh"].max()
        ),

        "maximum_terminal_corridor_violation_kwh": float(
            results["terminal_corridor_violation_kwh"].max()
        ),

        "total_lower_corridor_violation_kwh": float(
            results["lower_corridor_violation_kwh"].sum()
        ),

        "total_upper_corridor_violation_kwh": float(
            results["upper_corridor_violation_kwh"].sum()
        ),

        "maximum_power_balance_error_kw": float(
            checks["power_balance"]
        ),

        "maximum_pv_allocation_error_kw": float(
            checks["pv_allocation"]
        ),

        "maximum_battery_energy_error_kwh": float(
            checks["battery_energy_balance"]
        )
    }

    return results, summary


# ============================================================
# 6. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    results, summary = run_terminal_rule_based_ems(
        data,
        PARAMS.copy()
    )

    output_file = (
        RESULT_DIR / "terminal_rule_based_results_v2.csv"
    )

    summary_file = (
        RESULT_DIR / "terminal_rule_based_summary_v2.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        summary_file,
        index=False
    )

    print("\n===== TERMINAL-SOC-AWARE RULE-BASED EMS v2 =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    if summary["terminal_soc_met"]:
        print("\nTerminal SOC target: PASS")
    else:
        print("\nTerminal SOC target: NOT SATISFIED")

    print(f"\nResults saved: {output_file}")
    print(f"Summary saved: {summary_file}")
