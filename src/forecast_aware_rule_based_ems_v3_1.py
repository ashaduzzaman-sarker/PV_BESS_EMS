"""
Stage 4.21A.1: forecast-aware rule-based PV-BESS EMS v3.1.

v3.1 retains the v3 dispatch architecture and adds a conservative,
historical-error-adjusted estimate of future load-serving discharge
opportunity for the upper terminal-energy corridor.

Forecast error convention:
    epsilon_t = (actual_load_t - actual_pv_t)
                - (forecast_load_t - forecast_pv_t)

A negative residual means actual net load was lower than forecast, so the
forecast overestimated the battery's future load-serving discharge
opportunity. v3.1 uses a rolling lower quantile of residuals observed up to
and including the current interval. No future actual observations are used.

This is a forecast-based planning safeguard, not a mathematical guarantee
of terminal SOC. It does not change the lower reachability-floor method from
v3 and does not create discharge opportunities where actual load is absent.

Battery-to-grid export remains prohibited. Sell-price forecasts are retained
for audit but do not command battery discharge.
"""
from __future__ import annotations

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd

FORECAST_COLUMNS = [
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
]

REQUIRED_COLUMNS = [
    "hour", "pv_kw", "load_kw", "buy_price", "sell_price", *FORECAST_COLUMNS
]

PARAMETER_KEYS = (
    "battery_capacity_kwh",
    "time_step_hours",
    "max_charge_kw",
    "max_discharge_kw",
    "grid_import_limit_kw",
    "grid_export_limit_kw",
    "minimum_soc",
    "initial_soc",
    "maximum_soc",
    "terminal_soc",
    "charge_efficiency",
    "discharge_efficiency",
)


def _validate(df: pd.DataFrame, p: dict, horizon: int) -> pd.DataFrame:
    """Validate inputs and return a clean, zero-based copy."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("Input dataset is empty")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    missing_params = [k for k in PARAMETER_KEYS if k not in p]
    if missing_params:
        raise ValueError(f"Missing required parameters: {missing_params}")

    out = df.copy().reset_index(drop=True)
    for c in REQUIRED_COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="raise")
    numeric = out[REQUIRED_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Input has NaN or infinite values")

    for c in REQUIRED_COLUMNS[1:]:
        if (out[c] < 0).any():
            raise ValueError(f"Negative values are not allowed in {c}")

    if not out["hour"].is_monotonic_increasing or out["hour"].duplicated().any():
        raise ValueError("hour must be unique and chronological")
    if isinstance(horizon, bool) or int(horizon) != horizon or int(horizon) < 1:
        raise ValueError("horizon must be an integer >= 1")

    for key in (
        "battery_capacity_kwh", "time_step_hours", "max_charge_kw",
        "max_discharge_kw", "grid_import_limit_kw", "grid_export_limit_kw"
    ):
        value = float(p[key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")

    soc_values = [float(p[k]) for k in
                  ("minimum_soc", "initial_soc", "maximum_soc", "terminal_soc")]
    if not all(np.isfinite(x) for x in soc_values):
        raise ValueError("SOC parameters must be finite")
    lo_soc, initial_soc, hi_soc, terminal_soc = soc_values
    if not 0 <= lo_soc <= initial_soc <= hi_soc <= 1:
        raise ValueError("Invalid SOC bounds or initial SOC")
    if not lo_soc <= terminal_soc <= hi_soc:
        raise ValueError("Terminal SOC outside physical bounds")

    for k in ("charge_efficiency", "discharge_efficiency"):
        value = float(p[k])
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{k} must be finite and in (0, 1]")

    # v3.1 calibration options. Defaults preserve usability with a plain v3
    # parameter dictionary.
    window = p.get("terminal_error_window", 24)
    quantile = p.get("terminal_error_quantile", 0.10)
    min_samples = p.get("terminal_min_error_samples", 6)
    if isinstance(window, bool) or int(window) != window or int(window) < 1:
        raise ValueError("terminal_error_window must be an integer >= 1")
    if not np.isfinite(float(quantile)) or not 0 < float(quantile) < 0.5:
        raise ValueError("terminal_error_quantile must be in (0, 0.5)")
    if isinstance(min_samples, bool) or int(min_samples) != min_samples or int(min_samples) < 1:
        raise ValueError("terminal_min_error_samples must be an integer >= 1")

    return out


def _forecast_pv_first_delta(
    df: pd.DataFrame, start: int, stop: int, energy_start: float, p: dict
) -> float:
    """Simulate a simple PV-first battery response over [start, stop)."""
    dt = float(p["time_step_hours"])
    cap = float(p["battery_capacity_kwh"])
    eta_c = float(p["charge_efficiency"])
    eta_d = float(p["discharge_efficiency"])
    max_charge = float(p["max_charge_kw"])
    max_discharge = float(p["max_discharge_kw"])
    lo = float(p["minimum_soc"]) * cap
    hi = float(p["maximum_soc"]) * cap
    e = float(np.clip(energy_start, lo, hi))

    for j in range(start, stop):
        net = float(df.at[j, "pv_forecast_kw"]) - float(df.at[j, "load_forecast_kw"])
        if net > 0:
            pc = min(net, max_charge, max((hi - e) / (eta_c * dt), 0.0))
            e += eta_c * pc * dt
        elif net < 0:
            pd_kw = min(-net, max_discharge, max((e - lo) * eta_d / dt, 0.0))
            e -= pd_kw / eta_d * dt
    return e - float(energy_start)


def _forecast_discharge_opportunity(
    df: pd.DataFrame, start: int, stop: int, p: dict
) -> float:
    """v3 forecast estimate of battery-side energy removable by load service."""
    dt = float(p["time_step_hours"])
    eta_d = float(p["discharge_efficiency"])
    max_dis = float(p["max_discharge_kw"])
    opportunity = 0.0
    for j in range(start, stop):
        deficit = max(
            float(df.at[j, "load_forecast_kw"]) -
            float(df.at[j, "pv_forecast_kw"]), 0.0
        )
        opportunity += min(deficit, max_dis) / eta_d * dt
    return opportunity


def _robust_forecast_discharge_opportunity(
    df: pd.DataFrame,
    current_t: int,
    start: int,
    stop: int,
    p: dict,
) -> Tuple[float, float, bool, int]:
    """
    Estimate future discharge opportunity after a historical forecast-error
    adjustment.

    Only rows 0..current_t are used to estimate forecast error. Future actual
    PV/load values are never accessed by this helper.

    Returns:
        robust_opportunity_kwh,
        applied_error_quantile_kw (non-positive),
        calibration_available,
        historical_sample_count
    """
    dt = float(p["time_step_hours"])
    eta_d = float(p["discharge_efficiency"])
    max_dis = float(p["max_discharge_kw"])
    window = int(p.get("terminal_error_window", 24))
    quantile = float(p.get("terminal_error_quantile", 0.10))
    min_samples = int(p.get("terminal_min_error_samples", 6))

    hist_start = max(0, current_t - window + 1)
    hist = df.iloc[hist_start:current_t + 1]
    actual_net = hist["load_kw"].to_numpy(float) - hist["pv_kw"].to_numpy(float)
    forecast_net = (
        hist["load_forecast_kw"].to_numpy(float) -
        hist["pv_forecast_kw"].to_numpy(float)
    )
    errors = actual_net - forecast_net
    sample_count = int(len(errors))

    calibration_available = sample_count >= min_samples
    if calibration_available:
        # Negative residual quantile protects against overestimating future
        # net-load deficits. Positive values are not used to inflate opportunity.
        error_quantile = min(float(np.quantile(errors, quantile)), 0.0)
    else:
        error_quantile = 0.0

    opportunity = 0.0
    for j in range(start, stop):
        forecast_net_j = (
            float(df.at[j, "load_forecast_kw"]) -
            float(df.at[j, "pv_forecast_kw"])
        )
        conservative_net = max(forecast_net_j + error_quantile, 0.0)
        opportunity += min(conservative_net, max_dis) / eta_d * dt

    return opportunity, error_quantile, calibration_available, sample_count


def run_forecast_aware_ems_v3_1(
    df: pd.DataFrame, p: dict, horizon: int = 12
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run v3.1 forecast-aware rule-based PV-BESS EMS.

    The public interface and core dispatch structure match v3. The only
    intended dispatch refinement is the historical-error-adjusted upper
    terminal-energy corridor.
    """
    df = _validate(df, p, horizon)
    dt = float(p["time_step_hours"])
    cap = float(p["battery_capacity_kwh"])
    eta_c = float(p["charge_efficiency"])
    eta_d = float(p["discharge_efficiency"])
    e_min = float(p["minimum_soc"]) * cap
    e_max = float(p["maximum_soc"]) * cap
    e_target = float(p["terminal_soc"]) * cap
    e = float(p["initial_soc"]) * cap

    rows = []
    for t in range(len(df)):
        r = df.iloc[t]
        pv = float(r.pv_kw)
        load = float(r.load_kw)
        buy_now = float(r.buy_price)
        pv_load = min(pv, load)
        surplus = max(pv - pv_load, 0.0)
        deficit = max(load - pv_load, 0.0)
        e_before = e

        end = min(t + 1 + int(horizon), len(df))
        remaining_intervals = len(df) - (t + 1)

        future_delta = _forecast_pv_first_delta(df, t + 1, end, e_target, p)
        desired_e = float(np.clip(e_target - future_delta, e_min, e_max))

        # Retained from v3: optimistic lower reachability floor.
        max_physical_charge_kw = min(
            float(p["max_charge_kw"]), float(p["grid_import_limit_kw"])
        )
        future_charge = min(
            e_max - e_min,
            remaining_intervals * eta_c * max_physical_charge_kw * dt,
        )
        reachable_floor = max(e_min, e_target - future_charge)
        desired_e = max(desired_e, reachable_floor)

        # v3.1 upper terminal corridor: activate only when terminal time lies
        # within the prediction horizon. Historical residuals are causal.
        terminal_in_horizon = remaining_intervals <= int(horizon)
        if terminal_in_horizon:
            (
                discharge_opportunity,
                error_quantile,
                calibration_available,
                calibration_samples,
            ) = _robust_forecast_discharge_opportunity(
                df, t, t + 1, len(df), p
            )
            upper_terminal_energy = min(
                e_max, e_target + discharge_opportunity
            )
            desired_e = min(desired_e, upper_terminal_energy)
        else:
            discharge_opportunity = np.nan
            error_quantile = np.nan
            calibration_available = False
            calibration_samples = min(
                t + 1, int(p.get("terminal_error_window", 24))
            )
            upper_terminal_energy = np.nan

        future_buy = df.loc[t + 1:end - 1, "buy_price_forecast"]
        cheap_now = (len(future_buy) == 0) or (
            buy_now <= float(future_buy.min()) + 1e-12
        )
        requested_delta = desired_e - e

        pv_charge = grid_charge = batt_load = grid_load = 0.0
        pv_export = curtail = charge = discharge = 0.0

        if requested_delta > 1e-9:
            req_charge = min(
                float(p["max_charge_kw"]), requested_delta / (eta_c * dt)
            )
            pv_charge = min(surplus, req_charge)
            remaining_charge = max(req_charge - pv_charge, 0.0)
            grid_headroom = max(float(p["grid_import_limit_kw"]) - deficit, 0.0)
            terminal_override = e < reachable_floor - 1e-8
            if cheap_now or terminal_override or t == len(df) - 1:
                grid_charge = min(remaining_charge, grid_headroom)
            grid_load = deficit
            charge = pv_charge + grid_charge
            left_surplus = max(surplus - pv_charge, 0.0)
            pv_export = min(left_surplus, float(p["grid_export_limit_kw"]))
            curtail = max(left_surplus - pv_export, 0.0)

        elif requested_delta < -1e-9:
            req_dis = min(
                float(p["max_discharge_kw"]), (-requested_delta) * eta_d / dt
            )
            batt_load = min(
                deficit, req_dis, max((e - e_min) * eta_d / dt, 0.0)
            )
            grid_load = deficit - batt_load
            discharge = batt_load
            pv_export = min(surplus, float(p["grid_export_limit_kw"]))
            curtail = max(surplus - pv_export, 0.0)

        else:
            grid_load = deficit
            pv_export = min(surplus, float(p["grid_export_limit_kw"]))
            curtail = max(surplus - pv_export, 0.0)

        grid_import = grid_load + grid_charge
        if grid_import > float(p["grid_import_limit_kw"]) + 1e-8:
            raise RuntimeError(f"Grid import limit exceeded at row {t}")
        if charge > 1e-9 and discharge > 1e-9:
            raise RuntimeError(f"Simultaneous charge/discharge at row {t}")

        e = e_before + eta_c * charge * dt - discharge / eta_d * dt
        if e < e_min - 1e-7 or e > e_max + 1e-7:
            raise RuntimeError(f"SOC bound violated at row {t}: {e / cap:.6f}")
        e = float(np.clip(e, e_min, e_max))

        pv_res = pv_load + pv_charge + pv_export + curtail - pv
        power_res = pv_load + batt_load + grid_load - load
        batt_res = e - e_before - eta_c * charge * dt + discharge / eta_d * dt

        rows.append({
            "hour": r.hour,
            "pv_kw": pv,
            "load_kw": load,
            "buy_price": buy_now,
            "sell_price": float(r.sell_price),
            "pv_forecast_kw": float(r.pv_forecast_kw),
            "load_forecast_kw": float(r.load_forecast_kw),
            "buy_price_forecast": float(r.buy_price_forecast),
            "sell_price_forecast": float(r.sell_price_forecast),
            "pv_to_load_kw": pv_load,
            "pv_charge_kw": pv_charge,
            "grid_charge_kw": grid_charge,
            "battery_to_load_kw": batt_load,
            "grid_to_load_kw": grid_load,
            "charge_kw": charge,
            "discharge_kw": discharge,
            "grid_import_kw": grid_import,
            "grid_export_kw": pv_export,
            "curtailment_kw": curtail,
            "battery_export_kw": 0.0,
            "soc_start_pct": 100.0 * e_before / cap,
            "soc_end_pct": 100.0 * e / cap,
            "battery_energy_start_kwh": e_before,
            "battery_energy_end_kwh": e,
            "desired_energy_after_kwh": desired_e,
            "forecast_future_delta_kwh": future_delta,
            "reachable_energy_floor_kwh": reachable_floor,
            "forecast_discharge_opportunity_kwh": discharge_opportunity,
            "terminal_error_quantile_kw": error_quantile,
            "terminal_calibration_available": calibration_available,
            "terminal_calibration_samples": calibration_samples,
            "upper_terminal_energy_bound_kwh": upper_terminal_energy,
            "terminal_in_prediction_horizon": terminal_in_horizon,
            "power_balance_residual_kw": power_res,
            "pv_allocation_residual_kw": pv_res,
            "battery_energy_residual_kwh": batt_res,
        })

    out = pd.DataFrame(rows)
    terminal_soc = float(out["soc_end_pct"].iloc[-1])
    target_pct = 100.0 * float(p["terminal_soc"])
    deviation = abs(terminal_soc - target_pct)
    summary = {
        "controller": "Forecast-aware rule-based v3.1",
        "prediction_horizon_hours": int(horizon),
        "terminal_error_window": int(p.get("terminal_error_window", 24)),
        "terminal_error_quantile": float(p.get("terminal_error_quantile", 0.10)),
        "terminal_min_error_samples": int(p.get("terminal_min_error_samples", 6)),
        "initial_soc_pct": 100.0 * float(p["initial_soc"]),
        "terminal_soc_pct": terminal_soc,
        "terminal_soc_target_pct": target_pct,
        "terminal_soc_deviation_pp": deviation,
        "terminal_soc_met": deviation <= 0.01,
        "terminal_soc_tolerance_pp": 0.01,
        "minimum_observed_soc_pct": min(
            100.0 * float(p["initial_soc"]), float(out["soc_end_pct"].min())
        ),
        "maximum_observed_soc_pct": max(
            100.0 * float(p["initial_soc"]), float(out["soc_end_pct"].max())
        ),
        "terminal_infeasibility_flag": deviation > 0.01,
        "calibrated_terminal_intervals": int(
            out["terminal_calibration_available"].sum()
        ),
        "maximum_power_balance_error_kw": float(
            out["power_balance_residual_kw"].abs().max()
        ),
        "maximum_pv_allocation_error_kw": float(
            out["pv_allocation_residual_kw"].abs().max()
        ),
        "maximum_battery_energy_error_kwh": float(
            out["battery_energy_residual_kwh"].abs().max()
        ),
        "maximum_grid_import_kw": float(out["grid_import_kw"].max()),
        "maximum_grid_export_kw": float(out["grid_export_kw"].max()),
        "battery_export_energy_kwh": float(
            (out["battery_export_kw"] * dt).sum()
        ),
        "simultaneous_charge_discharge_intervals": int(
            ((out["charge_kw"] > 1e-9) & (out["discharge_kw"] > 1e-9)).sum()
        ),
    }
    return out, summary


# Backward-friendly alias for scripts that expect a shorter v3.1 function name.
run_ems_v3_1 = run_forecast_aware_ems_v3_1
