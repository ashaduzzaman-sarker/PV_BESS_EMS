import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

gymnasium = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_environment import BatterySystemConfig
from gymnasium_battery_env import BatteryEpisode, GymnasiumBatteryEnv


def make_episode(scenario_id, pv, load, condition="moderate"):
    data = pd.DataFrame({
        "hour": range(len(pv)),
        "pv_kw": pv,
        "load_kw": load,
        "buy_price": [0.2] * len(pv),
        "sell_price": [0.05] * len(pv),
        "pv_forecast_kw": pv,
        "load_forecast_kw": load,
        "buy_price_forecast": [0.2] * len(pv),
        "sell_price_forecast": [0.05] * len(pv),
    })
    return BatteryEpisode(
        scenario_id=scenario_id,
        forecast_condition=condition,
        data=data,
        input_path=f"scenario_{scenario_id:02d}/{condition}.csv",
        input_sha256=f"hash-{scenario_id}",
    )


def test_adapter_obeys_gymnasium_environment_contract():
    env = GymnasiumBatteryEnv(
        [make_episode(1, [0.0, 0.0], [1.0, 1.0])],
        forecast_horizon=1,
    )

    check_env(env, skip_render_check=True)
    env.close()


def test_normalized_actions_scale_by_charge_and_discharge_limits():
    episode = make_episode(1, [0.0, 0.0], [0.0, 5.0])
    env = GymnasiumBatteryEnv(
        [episode],
        config=BatterySystemConfig(max_charge_kw=4.0, max_discharge_kw=2.0),
        forecast_horizon=1,
        randomize_episodes=False,
    )
    observation, reset_info = env.reset(seed=7)
    assert observation.shape == (14,)
    assert reset_info["scenario_id"] == 1

    _, _, terminated, truncated, charge_info = env.step(
        np.array([0.5], dtype=np.float32)
    )
    assert not terminated and not truncated
    assert charge_info["requested_action_kw"] == pytest.approx(2.0)
    assert charge_info["charge_kw"] == pytest.approx(2.0)

    _, _, terminated, truncated, discharge_info = env.step(
        np.array([-0.5], dtype=np.float32)
    )
    assert terminated and not truncated
    assert discharge_info["requested_action_kw"] == pytest.approx(-1.0)
    assert discharge_info["discharge_kw"] == pytest.approx(1.0)


def test_random_episode_selection_is_reproducible_from_reset_seed():
    episodes = [
        make_episode(2, [0.0], [1.0]),
        make_episode(3, [0.0], [1.0]),
        make_episode(4, [0.0], [1.0]),
    ]
    first = GymnasiumBatteryEnv(episodes, forecast_horizon=1)
    second = GymnasiumBatteryEnv(episodes, forecast_horizon=1)

    _, first_info = first.reset(seed=321)
    _, second_info = second.reset(seed=321)

    assert first_info["scenario_id"] == second_info["scenario_id"]
