"""Causal, safety-projected PV-BESS environment for controller experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


ACTUAL_COLUMNS = ("pv_kw", "load_kw", "buy_price", "sell_price")
FORECAST_COLUMNS = (
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
)
REQUIRED_COLUMNS = ("hour", *ACTUAL_COLUMNS, *FORECAST_COLUMNS)


class InfeasibleOperatingPoint(RuntimeError):
    """Raised when grid and battery limits cannot supply the interval load."""


@dataclass(frozen=True)
class BatterySystemConfig:
    battery_capacity_kwh: float = 20.0
    initial_soc: float = 0.50
    minimum_soc: float = 0.20
    maximum_soc: float = 0.90
    terminal_soc: float = 0.50
    max_charge_kw: float = 5.0
    max_discharge_kw: float = 5.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    grid_import_limit_kw: float = 15.0
    grid_export_limit_kw: float = 10.0
    time_step_hours: float = 1.0
    battery_throughput_cost: float = 0.005
    curtailment_cost: float = 0.001
    terminal_soc_tolerance_pp: float = 0.01

    def __post_init__(self) -> None:
        positive = (
            "battery_capacity_kwh",
            "max_charge_kw",
            "max_discharge_kw",
            "grid_import_limit_kw",
            "grid_export_limit_kw",
            "time_step_hours",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        efficiencies = (self.charge_efficiency, self.discharge_efficiency)
        if not all(np.isfinite(value) and 0 < value <= 1 for value in efficiencies):
            raise ValueError("Charge and discharge efficiencies must be in (0, 1]")

        soc_values = (
            self.minimum_soc,
            self.initial_soc,
            self.maximum_soc,
            self.terminal_soc,
        )
        if not all(np.isfinite(value) for value in soc_values):
            raise ValueError("SOC values must be finite")
        if not 0 <= self.minimum_soc <= self.initial_soc <= self.maximum_soc <= 1:
            raise ValueError("Invalid SOC bounds or initial SOC")
        if not self.minimum_soc <= self.terminal_soc <= self.maximum_soc:
            raise ValueError("Terminal SOC is outside physical bounds")

        for name in ("battery_throughput_cost", "curtailment_cost"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            not np.isfinite(self.terminal_soc_tolerance_pp)
            or self.terminal_soc_tolerance_pp < 0
        ):
            raise ValueError("terminal_soc_tolerance_pp must be finite and nonnegative")


@dataclass(frozen=True)
class ForecastPoint:
    pv_kw: float
    load_kw: float
    buy_price: float
    sell_price: float


@dataclass(frozen=True)
class BatteryObservation:
    step_index: int
    soc: float
    pv_kw: float
    load_kw: float
    buy_price: float
    sell_price: float
    terminal_soc_target: float
    remaining_steps_fraction: float
    current_interval_available: bool
    forecasts: tuple[ForecastPoint, ...]
    forecast_mask: tuple[bool, ...]

    def as_array(self) -> np.ndarray:
        """Return a fixed-width float32 vector suitable for standard RL policies."""
        values = [
            float(self.step_index),
            self.soc,
            self.pv_kw,
            self.load_kw,
            self.buy_price,
            self.sell_price,
            self.terminal_soc_target,
            self.remaining_steps_fraction,
            float(self.current_interval_available),
        ]
        for point, valid in zip(self.forecasts, self.forecast_mask):
            values.extend(
                (
                    point.pv_kw,
                    point.load_kw,
                    point.buy_price,
                    point.sell_price,
                    float(valid),
                )
            )
        return np.asarray(values, dtype=np.float32)


class BatteryEnvironment:
    """Run one causal PV-BESS episode with a signed AC battery-power action.

    Positive actions request charging and negative actions request discharging.
    Battery SOC, battery power, grid power, and operating modes are enforced by
    deterministic projection. Load that cannot be served within the physical
    limits raises an error rather than being silently shed.

    Forecast observations contain only the next ``forecast_horizon`` forecast
    rows. Actual PV/load for future intervals are never exposed in observations.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        config: Optional[BatterySystemConfig] = None,
        forecast_horizon: int = 12,
        terminal_soc_penalty_per_kwh: float = 1.0,
    ) -> None:
        if (
            isinstance(forecast_horizon, bool)
            or not isinstance(forecast_horizon, (int, np.integer))
            or forecast_horizon < 1
        ):
            raise ValueError("forecast_horizon must be a positive integer")
        if (
            not np.isfinite(terminal_soc_penalty_per_kwh)
            or terminal_soc_penalty_per_kwh < 0
        ):
            raise ValueError("terminal_soc_penalty_per_kwh must be finite and nonnegative")

        self.config = config or BatterySystemConfig()
        self.forecast_horizon = int(forecast_horizon)
        self.terminal_soc_penalty_per_kwh = float(terminal_soc_penalty_per_kwh)
        self._data = self._validate_data(data)
        self._step_index = 0
        self._energy_kwh = self.config.initial_soc * self.config.battery_capacity_kwh
        self._done = False

    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if data.empty:
            raise ValueError("data must contain at least one interval")
        missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        result = data.loc[:, REQUIRED_COLUMNS].copy().reset_index(drop=True)
        for column in REQUIRED_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors="raise")
        values = result.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Input data contains NaN or infinite values")

        for column in (*ACTUAL_COLUMNS[:2], *FORECAST_COLUMNS[:2]):
            if (result[column] < 0).any():
                raise ValueError(f"{column} cannot be negative")
        for column in (*ACTUAL_COLUMNS[2:], *FORECAST_COLUMNS[2:]):
            if (result[column] < 0).any():
                raise ValueError(f"{column} cannot be negative")

        hours = result["hour"].to_numpy(dtype=float)
        if len(hours) > 1:
            differences = np.diff(hours)
            if np.any(differences <= 0):
                raise ValueError("hour values must be unique and chronological")
            if not np.allclose(
                differences,
                self.config.time_step_hours,
                rtol=0.0,
                atol=1e-8,
            ):
                raise ValueError("hour intervals must match time_step_hours")
        return result

    @property
    def energy_kwh(self) -> float:
        return self._energy_kwh

    def reset(
        self, seed: Optional[int] = None
    ) -> tuple[BatteryObservation, dict[str, Any]]:
        """Reset the deterministic episode; seed is accepted for API compatibility."""
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
            raise TypeError("seed must be an integer or None")
        self._step_index = 0
        self._energy_kwh = self.config.initial_soc * self.config.battery_capacity_kwh
        self._done = False
        return self._observation(), {"seed": None if seed is None else int(seed)}

    def _observation(self) -> BatteryObservation:
        capacity = self.config.battery_capacity_kwh
        soc = self._energy_kwh / capacity
        if self._step_index >= len(self._data):
            empty_forecast = ForecastPoint(0.0, 0.0, 0.0, 0.0)
            return BatteryObservation(
                step_index=self._step_index,
                soc=soc,
                pv_kw=0.0,
                load_kw=0.0,
                buy_price=0.0,
                sell_price=0.0,
                terminal_soc_target=self.config.terminal_soc,
                remaining_steps_fraction=0.0,
                current_interval_available=False,
                forecasts=(empty_forecast,) * self.forecast_horizon,
                forecast_mask=(False,) * self.forecast_horizon,
            )

        row = self._data.iloc[self._step_index]
        start = self._step_index + 1
        stop = min(start + self.forecast_horizon, len(self._data))
        forecasts = tuple(
            ForecastPoint(
                pv_kw=float(item.pv_forecast_kw),
                load_kw=float(item.load_forecast_kw),
                buy_price=float(item.buy_price_forecast),
                sell_price=float(item.sell_price_forecast),
            )
            for item in self._data.iloc[start:stop].itertuples(index=False)
        )
        valid_count = len(forecasts)
        empty_forecast = ForecastPoint(0.0, 0.0, 0.0, 0.0)
        forecasts += (empty_forecast,) * (self.forecast_horizon - valid_count)
        mask = (True,) * valid_count + (False,) * (self.forecast_horizon - valid_count)

        return BatteryObservation(
            step_index=self._step_index,
            soc=soc,
            pv_kw=float(row.pv_kw),
            load_kw=float(row.load_kw),
            buy_price=float(row.buy_price),
            sell_price=float(row.sell_price),
            terminal_soc_target=self.config.terminal_soc,
            remaining_steps_fraction=(
                (len(self._data) - self._step_index) / len(self._data)
            ),
            current_interval_available=True,
            forecasts=forecasts,
            forecast_mask=mask,
        )

    def step(
        self, action_kw: float
    ) -> tuple[BatteryObservation, float, bool, bool, dict[str, Any]]:
        """Project one signed battery-power action and advance one interval."""
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before stepping again")
        if isinstance(action_kw, bool) or not np.isscalar(action_kw):
            raise TypeError("action_kw must be a scalar number")
        requested = float(action_kw)
        if not np.isfinite(requested):
            raise ValueError("action_kw must be finite")

        p = self.config
        dt = p.time_step_hours
        capacity = p.battery_capacity_kwh
        min_energy = p.minimum_soc * capacity
        max_energy = p.maximum_soc * capacity
        energy_start = self._energy_kwh
        row = self._data.iloc[self._step_index]

        pv = float(row.pv_kw)
        load = float(row.load_kw)
        pv_to_load = min(pv, load)
        pv_surplus = max(pv - pv_to_load, 0.0)
        load_deficit = max(load - pv_to_load, 0.0)

        reasons: list[str] = []
        bounded_action = float(np.clip(requested, -p.max_discharge_kw, p.max_charge_kw))
        if abs(bounded_action - requested) > 1e-10:
            reasons.append("battery_power_limit")

        max_energy_discharge = max(
            0.0,
            (energy_start - min_energy) * p.discharge_efficiency / dt,
        )
        available_discharge = min(
            p.max_discharge_kw,
            max_energy_discharge,
            load_deficit,
        )
        required_discharge = max(
            0.0,
            load_deficit - p.grid_import_limit_kw,
        )
        if required_discharge > available_discharge + 1e-9:
            raise InfeasibleOperatingPoint(
                "Operating point is infeasible: grid import limit prevents "
                "serving load and battery discharge is insufficient"
            )

        charge_kw = 0.0
        discharge_kw = 0.0
        pv_to_charge = 0.0
        grid_to_charge = 0.0
        if bounded_action < 0.0:
            discharge_kw = min(
                available_discharge,
                max(-bounded_action, required_discharge),
            )
            if discharge_kw > -bounded_action + 1e-9:
                reasons.append("grid_import_limit_load_support")
            elif discharge_kw < -bounded_action - 1e-9:
                reasons.append("load_or_soc_limit")
        elif required_discharge > 0.0:
            discharge_kw = required_discharge
            reasons.append("grid_import_limit_load_support")
        else:
            max_energy_charge = max(
                0.0,
                (max_energy - energy_start) / (p.charge_efficiency * dt),
            )
            grid_to_load = load_deficit
            grid_headroom = max(p.grid_import_limit_kw - grid_to_load, 0.0)
            available_charge = min(
                p.max_charge_kw,
                max_energy_charge,
                pv_surplus + grid_headroom,
            )
            charge_kw = min(bounded_action, available_charge)
            pv_to_charge = min(pv_surplus, charge_kw)
            grid_to_charge = charge_kw - pv_to_charge
            if charge_kw < bounded_action - 1e-9:
                reasons.append("soc_or_grid_import_limit")

        grid_to_load = max(load_deficit - discharge_kw, 0.0)
        grid_import = grid_to_load + grid_to_charge
        remaining_pv = max(pv_surplus - pv_to_charge, 0.0)
        if grid_import > 1e-9:
            grid_export = 0.0
        else:
            grid_export = min(remaining_pv, p.grid_export_limit_kw)
        curtailment = max(remaining_pv - grid_export, 0.0)

        energy_end = energy_start + dt * (
            p.charge_efficiency * charge_kw
            - discharge_kw / p.discharge_efficiency
        )
        if energy_end < min_energy - 1e-8 or energy_end > max_energy + 1e-8:
            raise AssertionError("Safety projection produced an SOC violation")
        energy_end = float(np.clip(energy_end, min_energy, max_energy))

        power_balance_residual = (
            pv + grid_import + discharge_kw
            - load - charge_kw - grid_export - curtailment
        )
        pv_allocation_residual = (
            pv - pv_to_load - pv_to_charge - grid_export - curtailment
        )
        battery_energy_residual = (
            energy_end - energy_start
            - dt * (
                p.charge_efficiency * charge_kw
                - discharge_kw / p.discharge_efficiency
            )
        )
        grid_mode_violation = min(grid_import, grid_export)
        battery_mode_violation = min(charge_kw, discharge_kw)
        residuals = (
            power_balance_residual,
            pv_allocation_residual,
            battery_energy_residual,
            grid_mode_violation,
            battery_mode_violation,
        )
        if not all(np.isfinite(value) and abs(value) <= 1e-8 for value in residuals):
            raise AssertionError("Physical balance or operating-mode validation failed")
        if grid_import > p.grid_import_limit_kw + 1e-8:
            raise AssertionError("Safety projection exceeded the grid import limit")
        if grid_export > p.grid_export_limit_kw + 1e-8:
            raise AssertionError("Safety projection exceeded the grid export limit")

        self._energy_kwh = energy_end
        self._step_index += 1
        terminated = self._step_index == len(self._data)
        self._done = terminated

        throughput_kwh = (charge_kw + discharge_kw) * dt
        curtailment_kwh = curtailment * dt
        operating_cost = dt * (
            float(row.buy_price) * grid_import
            - float(row.sell_price) * grid_export
            + p.battery_throughput_cost * (charge_kw + discharge_kw)
            + p.curtailment_cost * curtailment
        )
        terminal_deviation_kwh = (
            energy_end - p.terminal_soc * capacity if terminated else None
        )
        terminal_penalty = (
            self.terminal_soc_penalty_per_kwh * abs(terminal_deviation_kwh)
            if terminal_deviation_kwh is not None
            else 0.0
        )
        reward = -(operating_cost + terminal_penalty)

        executed_action = charge_kw - discharge_kw
        if abs(executed_action - bounded_action) > 1e-9 and not reasons:
            reasons.append("physical_feasibility_projection")
        next_observation = self._observation()
        info: dict[str, Any] = {
            "requested_action_kw": requested,
            "bounded_action_kw": bounded_action,
            "executed_action_kw": executed_action,
            "action_was_projected": abs(executed_action - requested) > 1e-9,
            "projection_reasons": tuple(reasons),
            "pv_to_load_kw": pv_to_load,
            "pv_to_charge_kw": pv_to_charge,
            "grid_to_charge_kw": grid_to_charge,
            "battery_to_load_kw": discharge_kw,
            "grid_to_load_kw": grid_to_load,
            "charge_kw": charge_kw,
            "discharge_kw": discharge_kw,
            "grid_import_kw": grid_import,
            "grid_export_kw": grid_export,
            "battery_export_kw": 0.0,
            "curtailment_kw": curtailment,
            "energy_start_kwh": energy_start,
            "energy_end_kwh": energy_end,
            "soc_start_pct": 100.0 * energy_start / capacity,
            "soc_end_pct": 100.0 * energy_end / capacity,
            "power_balance_residual_kw": power_balance_residual,
            "pv_allocation_residual_kw": pv_allocation_residual,
            "battery_energy_residual_kwh": battery_energy_residual,
            "grid_mode_violation_kw": grid_mode_violation,
            "battery_mode_violation_kw": battery_mode_violation,
            "battery_throughput_kwh": throughput_kwh,
            "curtailment_kwh": curtailment_kwh,
            "operating_cost": operating_cost,
            "terminal_soc_penalty": terminal_penalty,
            "terminal_soc_deviation_kwh": terminal_deviation_kwh,
            "terminal_soc_met": (
                abs(100.0 * energy_end / capacity - 100.0 * p.terminal_soc)
                <= p.terminal_soc_tolerance_pp
                if terminated
                else None
            ),
        }
        return next_observation, float(reward), terminated, False, info
