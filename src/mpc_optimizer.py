
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pulp

from ems_optimizer import PARAMS


def _save_mpc_failure_diagnostics(
    local_vars,
    df,
    current_t,
    horizon,
    status,
    diagnostic_label=None,
):
    """
    Save the PuLP model, forecast window, and local variable
    information when an MPC optimization becomes infeasible.
    """
    project_root = Path(__file__).resolve().parents[1]
    output_dir = (
        project_root / "results" / "mpc_infeasibility_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    label = diagnostic_label or "unknown_case"
    label = re.sub(r"[^A-Za-z0-9_-]", "_", str(label))

    stem = f"{label}_h{horizon}_row{current_t}"

    # Save the exact data window supplied to this MPC optimization.
    window_end = min(current_t + horizon, len(df))
    window = df.iloc[current_t:window_end].copy()

    window_path = output_dir / f"{stem}_input_window.csv"
    window.to_csv(window_path, index=False)

    # Find the PuLP model without assuming its Python variable name.
    model_candidates = []

    for name, value in local_vars.items():
        if (
            hasattr(value, "writeLP")
            and callable(getattr(value, "writeLP"))
            and hasattr(value, "variables")
        ):
            model_candidates.append((name, value))

    lp_path = output_dir / f"{stem}_infeasible_model.lp"

    model_message = "No PuLP model object was found in local variables."

    if model_candidates:
        model_name, model = model_candidates[0]

        try:
            model.writeLP(str(lp_path))
            model_message = (
                f"Exported PuLP model variable '{model_name}' "
                f"to {lp_path}"
            )
        except Exception as exc:
            model_message = f"LP export failed: {exc}"

    # Save scalar and diagnostic local variables.
    diagnostic_path = output_dir / f"{stem}_diagnostics.txt"

    with open(diagnostic_path, "w", encoding="utf-8") as file:
        file.write("MPC INFEASIBILITY DIAGNOSTIC\n")
        file.write("=" * 65 + "\n")
        file.write(f"Case: {label}\n")
        file.write(f"Prediction horizon: {horizon}\n")
        file.write(f"Failed row: {current_t}\n")
        file.write(f"Solver status: {status}\n")
        file.write(f"Input window rows: {len(window)}\n")
        file.write(model_message + "\n\n")

        file.write("LOCAL VARIABLES\n")
        file.write("-" * 65 + "\n")

        for name, value in sorted(local_vars.items()):
            if name in {"df", "self"}:
                continue

            if any(
                value is candidate
                for _, candidate in model_candidates
            ):
                continue

            try:
                representation = repr(value)
            except Exception:
                representation = "<could not represent value>"

            if len(representation) > 3000:
                representation = representation[:3000] + "... [truncated]"

            file.write(f"{name} = {representation}\n")

    print(f"\n[DIAGNOSTIC] {model_message}")
    print(f"[DIAGNOSTIC] Input window: {window_path}")
    print(f"[DIAGNOSTIC] Variables: {diagnostic_path}")


def run_mpc_ems(
    df,
    p=None,
    horizon=6,
    terminal_penalty=0.05,
    diagnostic_label=None,
):
    """
    Receding-horizon MILP/MPC for PV-BESS-grid energy management.

    At each time step:
      - Current PV and load are treated as measured/known.
      - Future PV and load use forecasts.
      - The MILP is solved over the prediction horizon.
      - Only the first action is implemented.

    Battery-to-grid export is prohibited.
    Simultaneous battery charging/discharging is prohibited.
    Simultaneous grid import/export is prohibited.

    The actual final time step enforces the terminal SOC target.
    Intermediate prediction horizons use a soft terminal-energy penalty.

    Numerical safeguard:
      Tiny floating-point deviations (up to 1e-6 kWh) outside the
      physical battery-energy limits are snapped back to the boundary
      before the next optimization. Larger deviations raise an error.
    """

    if p is None:
        p = PARAMS.copy()
    else:
        p = p.copy()

    required = [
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

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy().reset_index(drop=True)

    if data.empty:
        raise ValueError("Input dataset is empty.")

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="raise")

    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("Input contains NaN or infinite values.")

    nonnegative_cols = [
        "pv_kw",
        "load_kw",
        "pv_forecast_kw",
        "load_forecast_kw",
    ]

    if (data[nonnegative_cols] < 0).any().any():
        raise ValueError("PV and load values must be nonnegative.")

    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("Prediction horizon must be a positive integer.")

    terminal_penalty = float(terminal_penalty)
    if not np.isfinite(terminal_penalty) or terminal_penalty < 0:
        raise ValueError("Terminal penalty must be finite and nonnegative.")

    capacity = float(p["battery_capacity_kwh"])
    min_soc = float(p["minimum_soc"])
    max_soc = float(p["maximum_soc"])
    initial_soc = float(p["initial_soc"])
    target_soc = float(p["terminal_soc"])

    max_charge = float(p["max_charge_kw"])
    max_discharge = float(p["max_discharge_kw"])
    eta_ch = float(p["charge_efficiency"])
    eta_dis = float(p["discharge_efficiency"])

    grid_import_limit = float(p["grid_import_limit_kw"])
    grid_export_limit = float(p["grid_export_limit_kw"])

    throughput_cost = float(p.get("battery_throughput_cost", 0.0))
    curtailment_cost = float(p.get("curtailment_cost", 0.0))
    dt = float(p.get("time_step_hours", 1.0))

    numeric_parameters = [
        capacity,
        min_soc,
        max_soc,
        initial_soc,
        target_soc,
        max_charge,
        max_discharge,
        eta_ch,
        eta_dis,
        grid_import_limit,
        grid_export_limit,
        throughput_cost,
        curtailment_cost,
        dt,
    ]

    if not np.isfinite(numeric_parameters).all():
        raise ValueError("One or more EMS parameters are not finite.")

    if capacity <= 0 or dt <= 0:
        raise ValueError("Battery capacity and time step must be positive.")

    if max_charge < 0 or max_discharge < 0:
        raise ValueError("Battery power limits must be nonnegative.")

    if grid_import_limit < 0 or grid_export_limit < 0:
        raise ValueError("Grid power limits must be nonnegative.")

    if not (0 < eta_ch <= 1 and 0 < eta_dis <= 1):
        raise ValueError("Battery efficiencies must be in (0, 1].")

    if not (0 <= min_soc <= initial_soc <= max_soc <= 1):
        raise ValueError("Invalid initial or physical SOC limits.")

    if not (min_soc <= target_soc <= max_soc):
        raise ValueError("Terminal SOC target is outside physical limits.")

    energy_min = min_soc * capacity
    energy_max = max_soc * capacity
    energy_tolerance_kwh = 1e-6

    energy = initial_soc * capacity
    target_energy = target_soc * capacity

    records = []

    for current_t in range(len(data)):

        # ---------------------------------------------------------
        # NUMERICAL SAFEGUARD
        # ---------------------------------------------------------
        # Correct only tiny floating-point drift at the physical
        # energy boundaries. Do not relax the actual SOC constraints.
        #
        # This addresses solver/accumulation differences such as:
        # 3.9999999568 kWh when the physical minimum is 4.0 kWh.
        # ---------------------------------------------------------

        if energy < energy_min:
            deviation = energy_min - energy

            if deviation <= energy_tolerance_kwh:
                energy = energy_min
            else:
                raise RuntimeError(
                    f"Battery energy below physical minimum at row "
                    f"{current_t}: {energy:.12f} kWh; "
                    f"minimum={energy_min:.12f} kWh; "
                    f"deviation={deviation:.12f} kWh"
                )

        elif energy > energy_max:
            deviation = energy - energy_max

            if deviation <= energy_tolerance_kwh:
                energy = energy_max
            else:
                raise RuntimeError(
                    f"Battery energy above physical maximum at row "
                    f"{current_t}: {energy:.12f} kWh; "
                    f"maximum={energy_max:.12f} kWh; "
                    f"deviation={deviation:.12f} kWh"
                )

        end_t = min(current_t + horizon, len(data))
        window = data.iloc[current_t:end_t].copy()
        n = len(window)

        # Current measurements are known.
        # Future steps use forecast PV and load.
        pv_values = window["pv_forecast_kw"].to_numpy(
            dtype=float
        ).copy()
        load_values = window["load_forecast_kw"].to_numpy(
            dtype=float
        ).copy()

        pv_values[0] = float(data.loc[current_t, "pv_kw"])
        load_values[0] = float(data.loc[current_t, "load_kw"])

        # Actual tariffs are used throughout the prediction horizon.
        # Future hours use tariff forecasts.
        buy_values = window[
            "buy_price_forecast"
        ].to_numpy(dtype=float).copy()

        sell_values = window[
            "sell_price_forecast"
        ].to_numpy(dtype=float).copy()

        # Current hour uses the known actual tariff.
        buy_values[0] = float(
            data.loc[current_t, "buy_price"]
        )

        sell_values[0] = float(
            data.loc[current_t, "sell_price"]
        )

        model = pulp.LpProblem(
            f"PV_BESS_MPC_{current_t}",
            pulp.LpMinimize,
        )

        # Energy-flow variables
        pv_to_load = pulp.LpVariable.dicts(
            "pv_to_load", range(n), lowBound=0
        )
        pv_to_charge = pulp.LpVariable.dicts(
            "pv_to_charge", range(n), lowBound=0
        )
        pv_to_export = pulp.LpVariable.dicts(
            "pv_to_export", range(n), lowBound=0
        )
        curtailment = pulp.LpVariable.dicts(
            "curtailment", range(n), lowBound=0
        )

        grid_to_load = pulp.LpVariable.dicts(
            "grid_to_load", range(n), lowBound=0
        )
        grid_to_charge = pulp.LpVariable.dicts(
            "grid_to_charge", range(n), lowBound=0
        )

        battery_to_load = pulp.LpVariable.dicts(
            "battery_to_load", range(n), lowBound=0
        )

        charge_mode = pulp.LpVariable.dicts(
            "charge_mode", range(n), cat="Binary"
        )
        grid_mode = pulp.LpVariable.dicts(
            "grid_mode", range(n), cat="Binary"
        )

        battery_energy = pulp.LpVariable.dicts(
            "battery_energy",
            range(n + 1),
            lowBound=energy_min,
            upBound=energy_max,
        )

        # Initial battery energy for this MPC window.
        model += battery_energy[0] == energy

        objective_terms = []

        for k in range(n):

            pv = float(pv_values[k])
            load = float(load_values[k])
            buy = float(buy_values[k])
            sell = float(sell_values[k])

            charge = pv_to_charge[k] + grid_to_charge[k]
            discharge = battery_to_load[k]
            grid_import = grid_to_load[k] + grid_to_charge[k]

            # PV allocation
            model += (
                pv_to_load[k]
                + pv_to_charge[k]
                + pv_to_export[k]
                + curtailment[k]
                == pv
            )

            # Local load balance
            model += (
                pv_to_load[k]
                + grid_to_load[k]
                + battery_to_load[k]
                == load
            )

            # Battery charging/discharging limits
            model += charge <= max_charge * charge_mode[k]
            model += discharge <= max_discharge * (1 - charge_mode[k])

            # Grid import/export limits and mutual exclusion
            model += grid_import <= grid_import_limit * grid_mode[k]
            model += (
                pv_to_export[k]
                <= grid_export_limit * (1 - grid_mode[k])
            )

            # Battery energy transition
            model += (
                battery_energy[k + 1]
                == battery_energy[k]
                + dt * (
                    eta_ch * charge
                    - discharge / eta_dis
                )
            )

            # Operating cost
            objective_terms.append(
                dt * (
                    buy * grid_import
                    - sell * pv_to_export[k]
                    + throughput_cost * (charge + discharge)
                    + curtailment_cost * curtailment[k]
                )
            )

        # Actual end-of-day terminal SOC constraint
        reaches_actual_end = end_t == len(data)

        if reaches_actual_end:
            model += battery_energy[n] == target_energy

        else:
            # Soft terminal-energy penalty at intermediate horizons.
            # This is a planning approximation, not a physical constraint.
            deviation_positive = pulp.LpVariable(
                "terminal_deviation_positive",
                lowBound=0,
            )
            deviation_negative = pulp.LpVariable(
                "terminal_deviation_negative",
                lowBound=0,
            )

            model += (
                battery_energy[n]
                - target_energy
                == deviation_positive - deviation_negative
            )

            objective_terms.append(
                terminal_penalty
                * (deviation_positive + deviation_negative)
            )

        model += pulp.lpSum(objective_terms)

        solver = pulp.PULP_CBC_CMD(msg=False)
        model.solve(solver)

        status = pulp.LpStatus[model.status]

        if status != "Optimal":
            _save_mpc_failure_diagnostics(
                local_vars=locals(),
                df=data,
                current_t=current_t,
                horizon=horizon,
                status=status,
                diagnostic_label=diagnostic_label,
            )
            raise RuntimeError(
                f"MPC optimization failed at row {current_t}. "
                f"Solver status: {status}"
            )

        # Implement only the first action.
        k = 0

        values = {
            "pv_to_load_kw": pulp.value(pv_to_load[k]),
            "pv_to_charge_kw": pulp.value(pv_to_charge[k]),
            "pv_to_export_kw": pulp.value(pv_to_export[k]),
            "curtailment_kw": pulp.value(curtailment[k]),
            "grid_to_load_kw": pulp.value(grid_to_load[k]),
            "grid_to_charge_kw": pulp.value(grid_to_charge[k]),
            "battery_to_load_kw": pulp.value(battery_to_load[k]),
        }

        charge_kw = (
            values["pv_to_charge_kw"]
            + values["grid_to_charge_kw"]
        )
        discharge_kw = values["battery_to_load_kw"]

        grid_import_kw = (
            values["grid_to_load_kw"]
            + values["grid_to_charge_kw"]
        )
        grid_export_kw = values["pv_to_export_kw"]

        actual_pv = float(data.loc[current_t, "pv_kw"])
        actual_load = float(data.loc[current_t, "load_kw"])

        energy_start = energy

        energy = energy + dt * (
            eta_ch * charge_kw
            - discharge_kw / eta_dis
        )

        soc_start = 100.0 * energy_start / capacity
        soc_end = 100.0 * energy / capacity

        power_residual = (
            values["pv_to_load_kw"]
            + values["grid_to_load_kw"]
            + discharge_kw
            - actual_load
        )

        pv_residual = (
            values["pv_to_load_kw"]
            + values["pv_to_charge_kw"]
            + values["pv_to_export_kw"]
            + values["curtailment_kw"]
            - actual_pv
        )

        battery_residual = (
            energy
            - energy_start
            - dt * (
                eta_ch * charge_kw
                - discharge_kw / eta_dis
            )
        )

        records.append({
            "hour": data.loc[current_t, "hour"],
            "pv_kw": actual_pv,
            "load_kw": actual_load,
            "pv_used_kw": (
                values["pv_to_load_kw"]
                + values["pv_to_charge_kw"]
                + values["pv_to_export_kw"]
            ),
            "pv_to_load_kw": values["pv_to_load_kw"],
            "pv_to_charge_kw": values["pv_to_charge_kw"],
            "pv_to_export_kw": values["pv_to_export_kw"],
            "grid_to_load_kw": values["grid_to_load_kw"],
            "grid_to_charge_kw": values["grid_to_charge_kw"],
            "battery_to_load_kw": discharge_kw,
            "charge_kw": charge_kw,
            "discharge_kw": discharge_kw,
            "grid_import_kw": grid_import_kw,
            "grid_export_kw": grid_export_kw,
            "battery_export_kw": 0.0,
            "curtailment_kw": values["curtailment_kw"],
            "soc_start_pct": soc_start,
            "soc_end_pct": soc_end,
            "battery_energy_start_kwh": energy_start,
            "battery_energy_end_kwh": energy,
            "power_balance_residual_kw": power_residual,
            "pv_allocation_residual_kw": pv_residual,
            "battery_energy_residual_kwh": battery_residual,
            "mpc_solver_status": status,
            "prediction_horizon": n,
        })

    results = pd.DataFrame(records)

    # Recalculate realized operating cost from the actions actually
    # implemented, using the actual tariffs and time-step duration.
    summary = {
        "objective_cost": float(
            (
                results["grid_import_kw"]
                * data["buy_price"].to_numpy()
                - results["grid_export_kw"]
                * data["sell_price"].to_numpy()
                + throughput_cost
                * (results["charge_kw"] + results["discharge_kw"])
                + curtailment_cost * results["curtailment_kw"]
            ).sum() * dt
        ),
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
                results["charge_kw"] + results["discharge_kw"]
            ).sum() * dt
        ),
        "pv_curtailment_kwh": float(
            results["curtailment_kw"].sum() * dt
        ),
        "minimum_soc_pct": float(results["soc_end_pct"].min()),
        "maximum_soc_pct": float(results["soc_end_pct"].max()),
        "terminal_soc_pct": float(results.iloc[-1]["soc_end_pct"]),
        "terminal_soc_target_pct": target_soc * 100,
        "terminal_soc_met": bool(
            abs(
                results.iloc[-1]["soc_end_pct"] - target_soc * 100
            ) <= 0.01
        ),
        "maximum_power_balance_error_kw": float(
            results["power_balance_residual_kw"].abs().max()
        ),
        "maximum_pv_allocation_error_kw": float(
            results["pv_allocation_residual_kw"].abs().max()
        ),
        "maximum_battery_energy_error_kwh": float(
            results["battery_energy_residual_kwh"].abs().max()
        ),
    }

    return results, summary
