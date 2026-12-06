
import numpy as np
import pandas as pd


FORECAST_COLUMNS = [
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
]


def validate_inputs(df, p):
    required = [
        "hour", "pv_kw", "load_kw",
        "buy_price", "sell_price",
        *FORECAST_COLUMNS,
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    df = df.copy().reset_index(drop=True)

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="raise")

    values = df[required].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Input contains non-finite values.")

    nonnegative = [
        "pv_kw", "load_kw", "buy_price", "sell_price",
        "pv_forecast_kw", "load_forecast_kw",
        "buy_price_forecast", "sell_price_forecast",
    ]

    for col in nonnegative:
        if (df[col] < 0).any():
            raise ValueError(f"{col} cannot be negative.")

    if not df["hour"].is_monotonic_increasing:
        raise ValueError("Hours must be chronological.")

    if df["hour"].duplicated().any():
        raise ValueError("Duplicate hours detected.")

    dt = float(p["time_step_hours"])
    if dt <= 0:
        raise ValueError("time_step_hours must be positive.")

    capacity = float(p["battery_capacity_kwh"])
    if capacity <= 0:
        raise ValueError("Battery capacity must be positive.")

    if not 0 <= p["minimum_soc"] <= p["maximum_soc"] <= 1:
        raise ValueError("Invalid SOC limits.")

    if not p["minimum_soc"] <= p["initial_soc"] <= p["maximum_soc"]:
        raise ValueError("Initial SOC is outside physical limits.")

    if not p["minimum_soc"] <= p["terminal_soc"] <= p["maximum_soc"]:
        raise ValueError("Terminal SOC is outside physical limits.")

    for key in ["charge_efficiency", "discharge_efficiency"]:
        if not 0 < p[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1].")

    for key in [
        "max_charge_kw", "max_discharge_kw",
        "grid_import_limit_kw", "grid_export_limit_kw",
    ]:
        if p[key] < 0:
            raise ValueError(f"{key} cannot be negative.")

    return df


def forecast_future_battery_delta(df, start, p, energy_now):
    """
    Estimate future battery energy changes using forecast PV/load.

    This is a simple PV-first forecast simulation:
    - PV surplus charges the battery.
    - PV deficit may discharge the battery.
    - No battery-to-grid export.
    - No grid charging in this forecast simulation.

    Returns the estimated net battery energy change over
    the remaining forecast horizon.
    """

    dt = p["time_step_hours"]
    eta_ch = p["charge_efficiency"]
    eta_dis = p["discharge_efficiency"]

    capacity = p["battery_capacity_kwh"]
    min_energy = p["minimum_soc"] * capacity
    max_energy = p["maximum_soc"] * capacity

    energy = float(energy_now)
    initial = energy

    for j in range(start, len(df)):
        pv = float(df.loc[j, "pv_forecast_kw"])
        load = float(df.loc[j, "load_forecast_kw"])

        surplus = max(pv - load, 0.0)
        deficit = max(load - pv, 0.0)

        if surplus > 0:
            charge = min(
                surplus,
                p["max_charge_kw"],
                (max_energy - energy) / (eta_ch * dt),
            )

            energy += eta_ch * charge * dt

        elif deficit > 0:
            discharge = min(
                deficit,
                p["max_discharge_kw"],
                (energy - min_energy) * eta_dis / dt,
            )

            energy -= discharge / eta_dis * dt

        energy = float(np.clip(
            energy, min_energy, max_energy
        ))

    return energy - initial


def run_forecast_aware_ems(df, p):
    """
    Receding-horizon forecast-aware rule-based EMS.

    Uses actual PV/load only for the current interval.
    Uses forecast PV/load for future intervals.
    Executes one action, then re-plans next interval.

    Terminal SOC is a target, not a hard constraint.
    """

    df = validate_inputs(df, p)

    dt = float(p["time_step_hours"])
    capacity = float(p["battery_capacity_kwh"])

    eta_ch = float(p["charge_efficiency"])
    eta_dis = float(p["discharge_efficiency"])

    min_energy = p["minimum_soc"] * capacity
    max_energy = p["maximum_soc"] * capacity
    terminal_energy = p["terminal_soc"] * capacity

    energy = p["initial_soc"] * capacity

    rows = []

    for t in range(len(df)):
        row = df.iloc[t]

        pv = float(row["pv_kw"])
        load = float(row["load_kw"])

        # ------------------------------------------------
        # 1. Forecast-derived desired energy after this hour
        # ------------------------------------------------

        future_delta = forecast_future_battery_delta(
            df, t + 1, p, terminal_energy
        )

        # If future forecasts indicate net charging,
        # current energy can be lower.
        # If they indicate net discharging,
        # current energy should be higher.
        desired_energy_after = float(np.clip(
            terminal_energy - future_delta,
            min_energy,
            max_energy,
        ))

        # ------------------------------------------------
        # 2. Current measured PV serves current load first
        # ------------------------------------------------

        pv_to_load = min(pv, load)

        surplus = max(pv - pv_to_load, 0.0)
        deficit = max(load - pv_to_load, 0.0)

        pv_to_charge = 0.0
        grid_to_charge = 0.0
        battery_to_load = 0.0
        grid_to_load = 0.0
        pv_to_export = 0.0
        curtailment = 0.0

        energy_before = energy

        requested_delta = desired_energy_after - energy

        # ------------------------------------------------
        # 3. Charging request
        # ------------------------------------------------

        if requested_delta > 1e-9:
            requested_charge_kw = min(
                p["max_charge_kw"],
                requested_delta / (eta_ch * dt),
            )

            # Use current PV surplus first.
            pv_to_charge = min(
                surplus,
                requested_charge_kw,
            )

            remaining_charge = max(
                requested_charge_kw - pv_to_charge,
                0.0,
            )

            # Grid charging is allowed only when the
            # current interval has sufficient import capacity.
            if deficit > 0:
                available_grid_for_charge = max(
                    p["grid_import_limit_kw"] - deficit,
                    0.0,
                )
            else:
                available_grid_for_charge = (
                    p["grid_import_limit_kw"]
                )

            grid_to_charge = min(
                remaining_charge,
                available_grid_for_charge,
            )

            grid_to_load = deficit

            remaining_surplus = max(
                surplus - pv_to_charge,
                0.0,
            )

            pv_to_export = min(
                remaining_surplus,
                p["grid_export_limit_kw"],
            )

            curtailment = max(
                remaining_surplus - pv_to_export,
                0.0,
            )

            charge_kw = pv_to_charge + grid_to_charge
            discharge_kw = 0.0

        # ------------------------------------------------
        # 4. Discharging request
        # ------------------------------------------------

        elif requested_delta < -1e-9:
            requested_discharge_kw = min(
                p["max_discharge_kw"],
                (-requested_delta) * eta_dis / dt,
            )

            # Battery can serve local deficit only.
            battery_to_load = min(
                deficit,
                requested_discharge_kw,
            )

            grid_to_load = max(
                deficit - battery_to_load,
                0.0,
            )

            # Remaining PV surplus is exported or curtailed.
            pv_to_export = min(
                surplus,
                p["grid_export_limit_kw"],
            )

            curtailment = max(
                surplus - pv_to_export,
                0.0,
            )

            charge_kw = 0.0
            discharge_kw = battery_to_load

        # ------------------------------------------------
        # 5. No battery action requested
        # ------------------------------------------------

        else:
            grid_to_load = deficit

            pv_to_export = min(
                surplus,
                p["grid_export_limit_kw"],
            )

            curtailment = max(
                surplus - pv_to_export,
                0.0,
            )

            charge_kw = 0.0
            discharge_kw = 0.0

        # ------------------------------------------------
        # 6. Enforce actual grid import limit
        # ------------------------------------------------

        grid_import_kw = grid_to_load + grid_to_charge

        if grid_import_kw > p["grid_import_limit_kw"] + 1e-8:
            raise RuntimeError(
                f"Grid import limit exceeded at row {t}."
            )

        grid_export_kw = pv_to_export

        # ------------------------------------------------
        # 7. Update battery energy from actual action
        # ------------------------------------------------

        energy = (
            energy
            + eta_ch * charge_kw * dt
            - discharge_kw / eta_dis * dt
        )

        if energy < min_energy - 1e-7:
            raise RuntimeError(
                f"Minimum SOC violated at row {t}."
            )

        if energy > max_energy + 1e-7:
            raise RuntimeError(
                f"Maximum SOC violated at row {t}."
            )

        energy = float(np.clip(
            energy, min_energy, max_energy
        ))

        # ------------------------------------------------
        # 8. Independent balance residuals
        # ------------------------------------------------

        pv_used = pv_to_load + pv_to_charge + pv_to_export

        power_residual = (
            pv_to_load
            + battery_to_load
            + grid_to_load
            - load
        )

        pv_residual = (
            pv_to_load
            + pv_to_charge
            + pv_to_export
            + curtailment
            - pv
        )

        battery_residual = (
            energy
            - energy_before
            - eta_ch * charge_kw * dt
            + discharge_kw / eta_dis * dt
        )

        # ------------------------------------------------
        # 9. Store results
        # ------------------------------------------------

        rows.append({
            "hour": row["hour"],
            "pv_kw": pv,
            "load_kw": load,

            "pv_used_kw": pv_used,
            "pv_to_load_kw": pv_to_load,
            "pv_charge_kw": pv_to_charge,
            "grid_charge_kw": grid_to_charge,
            "battery_to_load_kw": battery_to_load,

            "curtailment_kw": curtailment,
            "charge_kw": charge_kw,
            "discharge_kw": discharge_kw,

            "grid_to_load_kw": grid_to_load,
            "grid_import_kw": grid_import_kw,
            "grid_export_kw": grid_export_kw,

            "soc_start_pct": 100 * energy_before / capacity,
            "soc_end_pct": 100 * energy / capacity,

            "battery_energy_start_kwh": energy_before,
            "battery_energy_end_kwh": energy,

            "desired_energy_after_kwh": desired_energy_after,
            "forecast_future_delta_kwh": future_delta,

            "power_balance_residual_kw": power_residual,
            "pv_allocation_residual_kw": pv_residual,
            "battery_energy_residual_kwh": battery_residual,

            "battery_export_kw": 0.0,
        })

    results = pd.DataFrame(rows)

    terminal_soc = float(results["soc_end_pct"].iloc[-1])

    summary = {
        "controller": "Forecast-aware rule-based",
        "forecast_method": "Synthetic receding-horizon forecast",
        "initial_soc_pct": 100 * p["initial_soc"],
        "terminal_soc_pct": terminal_soc,
        "target_terminal_soc_pct": 100 * p["terminal_soc"],
        "terminal_soc_deviation_pp": abs(
            terminal_soc - 100 * p["terminal_soc"]
        ),
        "terminal_soc_met": abs(
            terminal_soc - 100 * p["terminal_soc"]
        ) <= 0.01,
        "minimum_soc_pct": min(
            100 * p["initial_soc"],
            results["soc_end_pct"].min()
        ),
        "maximum_soc_pct": max(
            100 * p["initial_soc"],
            results["soc_end_pct"].max()
        ),
        "maximum_power_balance_error_kw":
            results["power_balance_residual_kw"].abs().max(),
        "maximum_pv_allocation_error_kw":
            results["pv_allocation_residual_kw"].abs().max(),
        "maximum_battery_energy_error_kwh":
            results["battery_energy_residual_kwh"].abs().max(),
    }

    return results, summary
