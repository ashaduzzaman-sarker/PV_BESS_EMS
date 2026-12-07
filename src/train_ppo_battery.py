"""Train a single PPO baseline on the frozen Stage 4.18 training partition."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from battery_environment import (
    BatteryEnvironment,
    BatterySystemConfig,
    REQUIRED_COLUMNS,
)
from gymnasium_battery_env import BatteryEpisode, GymnasiumBatteryEnv
from rl_scenario_split import load_scenario_split


DATA_DIR = ROOT / "data" / "forecasts" / "stage_418"
SPLIT_PATH = ROOT / "configs" / "rl_scenario_split.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_episodes(
    partition: str,
    config: BatterySystemConfig,
    forecast_horizon: int,
) -> list[BatteryEpisode]:
    split = load_scenario_split(SPLIT_PATH)
    if partition not in ("train", "validation"):
        raise ValueError("Training runner accepts only train or validation data")

    episodes: list[BatteryEpisode] = []
    for scenario_id in split[partition]:
        scenario_actual: np.ndarray | None = None
        for condition in split["forecast_conditions_per_scenario"]:
            path = DATA_DIR / f"scenario_{scenario_id:02d}" / f"{condition}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing episode input: {path}")
            data = pd.read_csv(path)
            missing = [column for column in REQUIRED_COLUMNS if column not in data]
            if missing:
                raise ValueError(f"{path}: missing required columns {missing}")
            if len(data) != 168:
                raise ValueError(f"{path}: expected 168 hourly rows, found {len(data)}")
            if not (data["data_status"] == "SYNTHETIC_EXPERIMENTAL").all():
                raise ValueError(f"{path}: expected synthetic experimental input")
            if not (data["scenario_id"] == scenario_id).all():
                raise ValueError(f"{path}: scenario_id does not match the split")
            if not (data["forecast_condition"] == condition).all():
                raise ValueError(f"{path}: forecast condition does not match its path")
            hours = pd.to_numeric(data["hour"], errors="raise").to_numpy(float)
            if not np.array_equal(hours, np.arange(168, dtype=float)):
                raise ValueError(f"{path}: expected ordered hours 0..167")

            actual = data[["hour", "pv_kw", "load_kw", "buy_price", "sell_price"]]
            actual_values = actual.apply(pd.to_numeric, errors="raise").to_numpy(float)
            if not np.isfinite(actual_values).all():
                raise ValueError(f"{path}: actual inputs contain non-finite values")
            if scenario_actual is None:
                scenario_actual = actual_values
            elif not np.array_equal(scenario_actual, actual_values):
                raise ValueError(
                    f"Scenario {scenario_id}: actual profiles differ by forecast condition"
                )

            numeric_data = data.loc[:, REQUIRED_COLUMNS].apply(
                pd.to_numeric, errors="raise"
            )
            if not np.isfinite(numeric_data.to_numpy(float)).all():
                raise ValueError(f"{path}: required inputs contain non-finite values")
            BatteryEnvironment(
                numeric_data,
                config=config,
                forecast_horizon=forecast_horizon,
                terminal_soc_penalty_per_kwh=1.0,
            )
            episodes.append(
                BatteryEpisode(
                    scenario_id=scenario_id,
                    forecast_condition=condition,
                    data=numeric_data,
                    input_path=str(path),
                    input_sha256=sha256_file(path),
                )
            )
        if scenario_actual is None:
            raise ValueError(f"Scenario {scenario_id} has no forecast conditions")

    return episodes


def evaluate_policy(
    model: Any,
    normalization_path: Path,
    episodes: list[BatteryEpisode],
    config: BatterySystemConfig,
    forecast_horizon: int,
    terminal_penalty: float,
) -> pd.DataFrame:
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    rows: list[dict[str, Any]] = []
    for episode in episodes:
        raw_env = DummyVecEnv([
            lambda selected=episode: GymnasiumBatteryEnv(
                [selected],
                config=config,
                forecast_horizon=forecast_horizon,
                terminal_soc_penalty_per_kwh=terminal_penalty,
                randomize_episodes=False,
            )
        ])
        env = VecNormalize.load(str(normalization_path), raw_env)
        env.training = False
        env.norm_reward = False
        observation = env.reset()
        totals = {
            "reward": 0.0,
            "operating_cost": 0.0,
            "grid_import_kwh": 0.0,
            "grid_export_kwh": 0.0,
            "battery_charge_kwh": 0.0,
            "battery_discharge_kwh": 0.0,
            "battery_throughput_kwh": 0.0,
            "projection_intervals": 0,
            "max_power_balance_residual_kw": 0.0,
            "minimum_observed_soc_pct": float("inf"),
            "maximum_observed_soc_pct": float("-inf"),
        }
        terminal_info: dict[str, Any] | None = None
        done = False
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, rewards, dones, infos = env.step(action)
            info = infos[0]
            totals["reward"] += float(rewards[0])
            totals["operating_cost"] += float(info["operating_cost"])
            totals["grid_import_kwh"] += (
                float(info["grid_import_kw"]) * config.time_step_hours
            )
            totals["grid_export_kwh"] += (
                float(info["grid_export_kw"]) * config.time_step_hours
            )
            totals["battery_charge_kwh"] += (
                float(info["charge_kw"]) * config.time_step_hours
            )
            totals["battery_discharge_kwh"] += (
                float(info["discharge_kw"]) * config.time_step_hours
            )
            totals["battery_throughput_kwh"] += float(
                info["battery_throughput_kwh"]
            )
            totals["projection_intervals"] += int(info["action_was_projected"])
            totals["max_power_balance_residual_kw"] = max(
                totals["max_power_balance_residual_kw"],
                abs(float(info["power_balance_residual_kw"])),
            )
            totals["minimum_observed_soc_pct"] = min(
                totals["minimum_observed_soc_pct"],
                float(info["soc_start_pct"]),
                float(info["soc_end_pct"]),
            )
            totals["maximum_observed_soc_pct"] = max(
                totals["maximum_observed_soc_pct"],
                float(info["soc_start_pct"]),
                float(info["soc_end_pct"]),
            )
            if dones[0]:
                terminal_info = info
                done = True
        env.close()
        if terminal_info is None:
            raise RuntimeError("Evaluation episode ended without terminal info")
        rows.append({
            "scenario_id": episode.scenario_id,
            "forecast_condition": episode.forecast_condition,
            **totals,
            "projection_rate": totals["projection_intervals"] / 168.0,
            "minimum_soc_pct": totals["minimum_observed_soc_pct"],
            "maximum_soc_pct": totals["maximum_observed_soc_pct"],
            "terminal_soc_pct": float(terminal_info["soc_end_pct"]),
            "terminal_soc_deviation_pp": abs(
                float(terminal_info["soc_end_pct"])
                - 100.0 * config.terminal_soc
            ),
            "terminal_soc_met": bool(terminal_info["terminal_soc_met"]),
            "terminal_penalty_cost_units": float(
                terminal_info["terminal_soc_penalty"]
            ),
        })
    return pd.DataFrame(rows)


def train(args: argparse.Namespace) -> None:
    from gymnasium import __version__ as gymnasium_version
    from stable_baselines3 import PPO, __version__ as sb3_version
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import torch

    class EpisodeAuditCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.episode_audit: list[dict[str, Any]] = []
            self._active_episode: dict[str, Any] | None = None

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if self._active_episode is None:
                    self._active_episode = {
                        "episode_index": len(self.episode_audit) + 1,
                        "first_action_training_step": int(self.num_timesteps),
                        "scenario_id": int(info["scenario_id"]),
                        "forecast_condition": str(info["forecast_condition"]),
                        "steps_completed": 0,
                        "completed": False,
                    }
                    self.episode_audit.append(self._active_episode)
                self._active_episode["steps_completed"] += 1
                if done:
                    self._active_episode["completed"] = True
                    self._active_episode["completed_training_step"] = int(
                        self.num_timesteps
                    )
                    self._active_episode["terminal_soc_pct"] = float(
                        info["soc_end_pct"]
                    )
                    self._active_episode["terminal_soc_met"] = bool(
                        info["terminal_soc_met"]
                    )
                    self._active_episode = None
            return True

    if (
        args.n_steps < 2
        or args.batch_size < 1
        or args.batch_size > args.n_steps
        or args.n_steps % args.batch_size != 0
    ):
        raise ValueError(
            "Require n_steps >= 2 and batch_size to divide n_steps"
        )
    if args.n_epochs < 1:
        raise ValueError("n_epochs must be positive")
    if args.total_timesteps < args.n_steps:
        raise ValueError("total_timesteps must be at least one PPO rollout")
    if args.learning_rate <= 0 or not np.isfinite(args.learning_rate):
        raise ValueError("learning_rate must be finite and positive")
    if args.terminal_penalty < 0 or not np.isfinite(args.terminal_penalty):
        raise ValueError("terminal_penalty must be finite and nonnegative")
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    started = time.perf_counter()
    config = BatterySystemConfig()
    train_episodes = load_episodes("train", config, args.forecast_horizon)
    validation_episodes = load_episodes(
        "validation", config, args.forecast_horizon
    )
    train_env_raw = DummyVecEnv([
        lambda: GymnasiumBatteryEnv(
            train_episodes,
            config=config,
            forecast_horizon=args.forecast_horizon,
            terminal_soc_penalty_per_kwh=args.terminal_penalty,
        )
    ])
    train_env = VecNormalize(
        train_env_raw,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )
    policy_kwargs = {
        "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        "activation_fn": torch.nn.Tanh,
    }
    model = PPO(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        n_epochs=args.n_epochs,
        gamma=1.0,
        gae_lambda=0.95,
        ent_coef=0.0,
        clip_range=0.2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        device="cpu",
        verbose=args.verbose,
    )
    episode_callback = EpisodeAuditCallback()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=episode_callback,
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    model_path = output_dir / "ppo_battery_policy"
    normalization_path = output_dir / "observation_normalization.pkl"
    model.save(str(model_path))
    train_env.save(str(normalization_path))
    train_env.close()
    (output_dir / "training_episode_audit.json").write_text(
        json.dumps(episode_callback.episode_audit, indent=2) + "\n",
        encoding="utf-8",
    )

    validation = evaluate_policy(
        model,
        normalization_path,
        validation_episodes,
        config,
        args.forecast_horizon,
        args.terminal_penalty,
    )
    validation.to_csv(output_dir / "validation_metrics.csv", index=False)
    split_hash = sha256_file(SPLIT_PATH)
    input_hashes = {
        episode.input_path: episode.input_sha256
        for episode in (*train_episodes, *validation_episodes)
    }
    source_paths = (
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("gymnasium_battery_env.py"),
        Path(__file__).resolve().with_name("battery_environment.py"),
        Path(__file__).resolve().with_name("rl_scenario_split.py"),
        SPLIT_PATH,
    )
    source_hashes = {
        str(path): sha256_file(path)
        for path in source_paths
    }
    manifest = {
        "experiment_id": "stage_ppo_initial_baseline",
        "status": "completed",
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "training_partition": "train",
        "validation_partition": "validation",
        "test_partition_used": False,
        "scenario_split_path": str(SPLIT_PATH),
        "scenario_split_sha256": split_hash,
        "train_scenario_ids": sorted({e.scenario_id for e in train_episodes}),
        "validation_scenario_ids": sorted(
            {e.scenario_id for e in validation_episodes}
        ),
        "train_episode_cases": [
            {"scenario_id": e.scenario_id, "forecast_condition": e.forecast_condition}
            for e in train_episodes
        ],
        "validation_episode_cases": [
            {"scenario_id": e.scenario_id, "forecast_condition": e.forecast_condition}
            for e in validation_episodes
        ],
        "input_sha256": input_hashes,
        "source_sha256": source_hashes,
        "system_config": config.__dict__,
        "forecast_horizon_steps": args.forecast_horizon,
        "terminal_soc_penalty_cost_units_per_kwh": args.terminal_penalty,
        "action": "one signed AC power request in [-1, 1], scaled to charge/discharge limits",
        "observation_normalization": (
            "VecNormalize trained on training-partition episodes and frozen for validation"
        ),
        "ppo": {
            "seed": args.seed,
            "requested_timesteps": args.total_timesteps,
            "actual_timesteps": int(model.num_timesteps),
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "n_epochs": args.n_epochs,
            "gamma": 1.0,
            "gae_lambda": 0.95,
            "ent_coef": 0.0,
            "clip_range": 0.2,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_architecture": {"policy": [64, 64], "value": [64, 64]},
            "activation": "torch.nn.Tanh",
            "device": "cpu",
        },
        "training_episode_audit": episode_callback.episode_audit,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "gymnasium": gymnasium_version,
            "stable_baselines3": sb3_version,
            "torch": torch.__version__,
        },
        "runtime_seconds": time.perf_counter() - started,
        "outputs": {
            "model": model_path.with_suffix(".zip").name,
            "observation_normalization": normalization_path.name,
            "training_episode_audit": "training_episode_audit.json",
            "validation_metrics": "validation_metrics.csv",
        },
        "data_limitations": (
            "Synthetic controlled perturbations of one base profile; "
            "test scenarios were not used, but the split is not study-blind."
        ),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print(validation.to_string(index=False))
    print(f"\nSaved PPO baseline under: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--terminal-penalty", type=float, default=1.0)
    parser.add_argument("--forecast-horizon", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42108)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
