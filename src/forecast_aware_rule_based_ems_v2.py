"""Stage 4.21: transparent 12-hour forecast-aware rule-based PV-BESS EMS.

This controller is deliberately separate from the original controller.
It uses current measured PV/load/tariffs and forecasts for at most the next
12 intervals. It is a heuristic benchmark, not an optimizer. Terminal SOC
is actively safeguarded but is not mathematically guaranteed when realized
conditions make the target unreachable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORECAST_COLUMNS = [
    "pv_forecast_kw", "load_forecast_kw",
    "buy_price_forecast", "sell_price_forecast",
]


def _validate(df: pd.DataFrame, p: dict, horizon: int) -> pd.DataFrame:
    required = ["hour", "pv_kw", "load_kw", "buy_price", "sell_price", *FORECAST_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Input dataset is empty")
    out = df.copy().reset_index(drop=True)
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="raise")
    if not np.isfinite(out[required].to_numpy(float)).all():
        raise ValueError("Input has NaN or infinite values")
    for c in required[1:]:
        if (out[c] < 0).any():
            raise ValueError(f"Negative values are not allowed in {c}")
    if not out.hour.is_monotonic_increasing or out.hour.duplicated().any():
        raise ValueError("hour must be unique and chronological")
    if int(horizon) < 1:
        raise ValueError("horizon must be >= 1")
    if p["battery_capacity_kwh"] <= 0 or p["time_step_hours"] <= 0:
        raise ValueError("Battery capacity and time step must be positive")
    if not 0 <= p["minimum_soc"] <= p["initial_soc"] <= p["maximum_soc"] <= 1:
        raise ValueError("Invalid SOC bounds or initial SOC")
    if not p["minimum_soc"] <= p["terminal_soc"] <= p["maximum_soc"]:
        raise ValueError("Terminal SOC outside physical bounds")
    for k in ("charge_efficiency", "discharge_efficiency"):
        if not 0 < p[k] <= 1:
            raise ValueError(f"{k} must be in (0, 1]")
    return out


def _forecast_pv_first_delta(df: pd.DataFrame, start: int, stop: int,
                             energy_start: float, p: dict) -> float:
    """Simulate simple PV-first battery response over [start, stop)."""
    dt = p["time_step_hours"]
    cap = p["battery_capacity_kwh"]
    lo, hi = p["minimum_soc"] * cap, p["maximum_soc"] * cap
    e = float(np.clip(energy_start, lo, hi))
    for j in range(start, stop):
        pv = float(df.at[j, "pv_forecast_kw"])
        load = float(df.at[j, "load_forecast_kw"])
        net = pv - load
        if net > 0:
            pc = min(net, p["max_charge_kw"], (hi - e) / (p["charge_efficiency"] * dt))
            e += p["charge_efficiency"] * pc * dt
        elif net < 0:
            pd = min(-net, p["max_discharge_kw"], (e - lo) * p["discharge_efficiency"] / dt)
            e -= pd / p["discharge_efficiency"] * dt
    return e - energy_start


def run_forecast_aware_ems_v2(df: pd.DataFrame, p: dict, horizon: int = 12):
    """Run causal rule-based dispatch; returns (dispatch dataframe, summary)."""
    df = _validate(df, p, horizon)
    dt = float(p["time_step_hours"])
    cap = float(p["battery_capacity_kwh"])
    eta_c, eta_d = float(p["charge_efficiency"]), float(p["discharge_efficiency"])
    e_min, e_max = p["minimum_soc"] * cap, p["maximum_soc"] * cap
    e_target = p["terminal_soc"] * cap
    e = p["initial_soc"] * cap
    rows = []

    for t in range(len(df)):
        r = df.iloc[t]
        pv, load = float(r.pv_kw), float(r.load_kw)
        buy_now = float(r.buy_price)
        pv_load = min(pv, load)
        surplus, deficit = max(pv - pv_load, 0.0), max(load - pv_load, 0.0)
        e_before = e
        end = min(t + 1 + horizon, len(df))

        # Forecast-based SOC target: offset expected PV-first battery movement
        # over the next 12 intervals relative to the required terminal energy.
        future_delta = _forecast_pv_first_delta(df, t + 1, end, e_target, p)
        desired_e = float(np.clip(e_target - future_delta, e_min, e_max))

        # Terminal reachability safeguard: reserve enough current energy to
        # leave physically possible future charging opportunity available.
        # Beyond the 12-hour forecast window, no future forecast values are read.
        # This optimistic bound is not a guarantee under forecast error or
        # adverse future grid/load conditions.
        remaining_intervals = len(df) - (t + 1)
        # Do not inspect forecasts beyond the 12-hour prediction window.
        # For terminal reachability, use only an optimistic physical upper
        # bound on future charging capability (not future PV/load forecasts).
        max_physical_charge_kw = min(
            p["max_charge_kw"], p["grid_import_limit_kw"]
        )
        future_charge_kwh = min(
            e_max - e_min,
            remaining_intervals * eta_c * max_physical_charge_kw * dt,
        )
        reachable_floor = max(e_min, e_target - future_charge_kwh)
        desired_e = max(desired_e, reachable_floor)

        # Transparent tariff rule: grid charging is economically encouraged
        # only when the current buy tariff is no greater than the minimum
        # forecast buy tariff over the next horizon. Terminal safeguard can
        # override this preference when charging is needed to preserve reachability.
        future_buy = df.loc[t + 1:end - 1, "buy_price_forecast"]
        cheap_now = (len(future_buy) == 0) or (buy_now <= float(future_buy.min()) + 1e-12)
        requested_delta = desired_e - e

        pv_charge = grid_charge = batt_load = grid_load = pv_export = curtail = 0.0
        charge = discharge = 0.0
        if requested_delta > 1e-9:
            req_charge = min(p["max_charge_kw"], requested_delta / (eta_c * dt))
            pv_charge = min(surplus, req_charge)
            remaining = max(req_charge - pv_charge, 0.0)
            grid_headroom = max(p["grid_import_limit_kw"] - deficit, 0.0)
            terminal_override = e < reachable_floor - 1e-8
            if cheap_now or terminal_override or t == len(df) - 1:
                grid_charge = min(remaining, grid_headroom)
            grid_load = deficit
            charge = pv_charge + grid_charge
            left_surplus = max(surplus - pv_charge, 0.0)
            pv_export = min(left_surplus, p["grid_export_limit_kw"])
            curtail = max(left_surplus - pv_export, 0.0)
        elif requested_delta < -1e-9:
            req_dis = min(p["max_discharge_kw"], (-requested_delta) * eta_d / dt)
            batt_load = min(deficit, req_dis, max((e - e_min) * eta_d / dt, 0.0))
            grid_load = deficit - batt_load
            discharge = batt_load
            pv_export = min(surplus, p["grid_export_limit_kw"])
            curtail = max(surplus - pv_export, 0.0)
        else:
            grid_load = deficit
            pv_export = min(surplus, p["grid_export_limit_kw"])
            curtail = max(surplus - pv_export, 0.0)

        grid_import = grid_load + grid_charge
        if grid_import > p["grid_import_limit_kw"] + 1e-8:
            raise RuntimeError(f"Grid import limit exceeded at row {t}")
        if charge > 1e-9 and discharge > 1e-9:
            raise RuntimeError(f"Simultaneous charge/discharge at row {t}")
        e = e_before + eta_c * charge * dt - discharge / eta_d * dt
        if e < e_min - 1e-7 or e > e_max + 1e-7:
            raise RuntimeError(f"SOC bound violated at row {t}: {e/cap:.6f}")
        e = float(np.clip(e, e_min, e_max))

        pv_res = pv_load + pv_charge + pv_export + curtail - pv
        power_res = pv_load + batt_load + grid_load - load
        batt_res = e - e_before - eta_c * charge * dt + discharge / eta_d * dt
        rows.append({
            "hour": r.hour, "pv_kw": pv, "load_kw": load,
            "buy_price": buy_now, "sell_price": float(r.sell_price),
            "pv_forecast_kw": float(r.pv_forecast_kw),
            "load_forecast_kw": float(r.load_forecast_kw),
            "buy_price_forecast": float(r.buy_price_forecast),
            "sell_price_forecast": float(r.sell_price_forecast),
            "pv_to_load_kw": pv_load, "pv_charge_kw": pv_charge,
            "grid_charge_kw": grid_charge, "battery_to_load_kw": batt_load,
            "grid_to_load_kw": grid_load, "charge_kw": charge,
            "discharge_kw": discharge, "grid_import_kw": grid_import,
            "grid_export_kw": pv_export, "curtailment_kw": curtail,
            "battery_export_kw": 0.0,
            "soc_start_pct": 100 * e_before / cap,
            "soc_end_pct": 100 * e / cap,
            "battery_energy_start_kwh": e_before,
            "battery_energy_end_kwh": e,
            "desired_energy_after_kwh": desired_e,
            "forecast_future_delta_kwh": future_delta,
            "reachable_energy_floor_kwh": reachable_floor,
            "power_balance_residual_kw": power_res,
            "pv_allocation_residual_kw": pv_res,
            "battery_energy_residual_kwh": batt_res,
        })

    out = pd.DataFrame(rows)
    terminal_soc = float(out.soc_end_pct.iloc[-1])
    summary = {
        "controller": "Forecast-aware rule-based v2",
        "prediction_horizon_hours": int(horizon),
        "initial_soc_pct": 100 * p["initial_soc"],
        "terminal_soc_pct": terminal_soc,
        "terminal_soc_target_pct": 100 * p["terminal_soc"],
        "terminal_soc_deviation_pp": abs(terminal_soc - 100 * p["terminal_soc"]),
        "terminal_soc_met": abs(terminal_soc - 100 * p["terminal_soc"]) <= 0.01,
        "minimum_observed_soc_pct": min(100 * p["initial_soc"], float(out.soc_end_pct.min())),
        "maximum_observed_soc_pct": max(100 * p["initial_soc"], float(out.soc_end_pct.max())),
        "maximum_power_balance_error_kw": float(out.power_balance_residual_kw.abs().max()),
        "maximum_pv_allocation_error_kw": float(out.pv_allocation_residual_kw.abs().max()),
        "maximum_battery_energy_error_kwh": float(out.battery_energy_residual_kwh.abs().max()),
    }
    return out, summary
