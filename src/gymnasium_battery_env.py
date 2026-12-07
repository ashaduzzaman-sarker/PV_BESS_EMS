"""Gymnasium adapter for the deterministic battery simulation environment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from battery_environment import BatteryEnvironment, BatterySystemConfig


@dataclass(frozen=True)
class BatteryEpisode:
    scenario_id: int
    forecast_condition: str
    data: pd.DataFrame
    input_path: str
    input_sha256: str


class GymnasiumBatteryEnv(gym.Env[np.ndarray, np.ndarray]):
    """Expose signed normalized battery power as a bounded continuous action."""

    metadata: dict[str, Any] = {}

    def __init__(
        self,
        episodes: Sequence[BatteryEpisode],
        config: BatterySystemConfig | None = None,
        forecast_horizon: int = 12,
        terminal_soc_penalty_per_kwh: float = 1.0,
        randomize_episodes: bool = True,
    ) -> None:
        super().__init__()
        if not episodes:
            raise ValueError("episodes must contain at least one scenario")
        if (
            isinstance(forecast_horizon, bool)
            or not isinstance(forecast_horizon, int)
            or forecast_horizon < 1
        ):
            raise ValueError("forecast_horizon must be a positive integer")
        if (
            not np.isfinite(terminal_soc_penalty_per_kwh)
            or terminal_soc_penalty_per_kwh < 0
        ):
            raise ValueError("terminal penalty must be finite and nonnegative")

        self.config = config or BatterySystemConfig()
        self.forecast_horizon = forecast_horizon
        self.terminal_soc_penalty_per_kwh = float(
            terminal_soc_penalty_per_kwh
        )
        self.randomize_episodes = bool(randomize_episodes)
        self._episodes = tuple(episodes)
        lengths = {len(episode.data) for episode in self._episodes}
        if len(lengths) != 1 or next(iter(lengths)) < 1:
            raise ValueError("All episodes must have the same nonzero length")

        observation_size = 9 + 5 * forecast_horizon
        self.observation_space = spaces.Box(
            low=np.zeros(observation_size, dtype=np.float32),
            high=np.full(
                observation_size,
                np.finfo(np.float32).max,
                dtype=np.float32,
            ),
            shape=(observation_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self._battery: BatteryEnvironment | None = None
        self._selected_episode: BatteryEpisode | None = None

        for episode in self._episodes:
            BatteryEnvironment(
                episode.data,
                config=self.config,
                forecast_horizon=self.forecast_horizon,
                terminal_soc_penalty_per_kwh=self.terminal_soc_penalty_per_kwh,
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options:
            raise ValueError(f"Unsupported reset options: {sorted(options)}")

        if self.randomize_episodes:
            index = int(self.np_random.integers(len(self._episodes)))
        else:
            index = 0
        self._selected_episode = self._episodes[index]
        self._battery = BatteryEnvironment(
            self._selected_episode.data,
            config=self.config,
            forecast_horizon=self.forecast_horizon,
            terminal_soc_penalty_per_kwh=self.terminal_soc_penalty_per_kwh,
        )
        observation, _ = self._battery.reset()
        return observation.as_array(), {
            "scenario_id": self._selected_episode.scenario_id,
            "forecast_condition": self._selected_episode.forecast_condition,
            "input_sha256": self._selected_episode.input_sha256,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._battery is None or self._selected_episode is None:
            raise RuntimeError("Call reset() before step()")
        normalized_action = np.asarray(action, dtype=np.float32)
        if normalized_action.shape != (1,):
            raise ValueError("action must have shape (1,)")
        if not np.isfinite(normalized_action).all():
            raise ValueError("action must contain only finite values")

        clipped_action = float(np.clip(normalized_action[0], -1.0, 1.0))
        if clipped_action >= 0.0:
            requested_power_kw = clipped_action * self.config.max_charge_kw
        else:
            requested_power_kw = clipped_action * self.config.max_discharge_kw

        observation, reward, terminated, truncated, info = self._battery.step(
            requested_power_kw
        )
        info["normalized_action"] = clipped_action
        info["action_was_clipped"] = (
            clipped_action != float(normalized_action[0])
        )
        info["scenario_id"] = self._selected_episode.scenario_id
        info["forecast_condition"] = self._selected_episode.forecast_condition
        return observation.as_array(), reward, terminated, truncated, info
