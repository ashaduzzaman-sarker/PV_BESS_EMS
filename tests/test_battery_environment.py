import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_environment import BatteryEnvironment, BatterySystemConfig


def make_data(pv, load):
    n = len(pv)
    return pd.DataFrame({
        "hour": range(n),
        "pv_kw": pv,
        "load_kw": load,
        "buy_price": [0.20] * n,
        "sell_price": [0.05] * n,
        "pv_forecast_kw": pv,
        "load_forecast_kw": load,
        "buy_price_forecast": [0.20] * n,
        "sell_price_forecast": [0.05] * n,
    })


def test_charge_and_discharge_follow_battery_energy_equation():
    charging = BatteryEnvironment(make_data([6.0], [4.0]))
    _, _, terminated, _, charge_info = charging.step(5.0)

    assert terminated
    assert charge_info["charge_kw"] == pytest.approx(5.0)
    assert charge_info["pv_to_charge_kw"] == pytest.approx(2.0)
    assert charge_info["grid_to_charge_kw"] == pytest.approx(3.0)
    assert charge_info["energy_end_kwh"] == pytest.approx(10.0 + 0.95 * 5.0)

    discharging = BatteryEnvironment(make_data([0.0], [5.0]))
    _, _, _, _, discharge_info = discharging.step(-5.0)
    assert discharge_info["discharge_kw"] == pytest.approx(5.0)
    assert discharge_info["energy_end_kwh"] == pytest.approx(10.0 - 5.0 / 0.95)


def test_energy_state_is_continuous_across_steps():
    env = BatteryEnvironment(make_data([6.0, 0.0], [4.0, 5.0]))
    _, _, first_terminated, _, first = env.step(5.0)
    observation, _, second_terminated, _, second = env.step(-2.0)

    assert not first_terminated and second_terminated
    assert second["energy_start_kwh"] == pytest.approx(first["energy_end_kwh"])
    assert second["energy_end_kwh"] == pytest.approx(
        first["energy_end_kwh"] - 2.0 / 0.95
    )
    assert observation.soc == pytest.approx(second["energy_end_kwh"] / 20.0)


def test_safety_projection_respects_soc_and_grid_limits():
    full_config = BatterySystemConfig(initial_soc=0.90)
    full = BatteryEnvironment(make_data([0.0], [0.0]), full_config)
    _, _, _, _, full_info = full.step(5.0)
    assert full_info["charge_kw"] == 0.0
    assert full_info["action_was_projected"]

    minimum_config = BatterySystemConfig(initial_soc=0.20)
    minimum = BatteryEnvironment(make_data([0.0], [5.0]), minimum_config)
    _, _, _, _, minimum_info = minimum.step(-5.0)
    assert minimum_info["discharge_kw"] == 0.0
    assert minimum_info["soc_end_pct"] == pytest.approx(20.0)

    load_case = BatteryEnvironment(make_data([0.0], [18.0]))
    _, _, _, _, load_info = load_case.step(0.0)
    assert load_info["discharge_kw"] == pytest.approx(3.0)
    assert load_info["grid_import_kw"] == pytest.approx(15.0)
    assert "grid_import_limit_load_support" in load_info["projection_reasons"]

    at_minimum = BatterySystemConfig(initial_soc=0.20)
    infeasible = BatteryEnvironment(make_data([0.0], [18.0]), at_minimum)
    energy_before = infeasible.energy_kwh
    with pytest.raises(RuntimeError, match="Operating point is infeasible"):
        infeasible.step(0.0)
    assert infeasible.energy_kwh == energy_before


def test_grid_charge_uses_only_import_headroom():
    env = BatteryEnvironment(make_data([0.0], [12.0]))
    _, _, _, _, info = env.step(5.0)

    assert info["grid_to_load_kw"] == pytest.approx(12.0)
    assert info["grid_to_charge_kw"] == pytest.approx(3.0)
    assert info["grid_import_kw"] == pytest.approx(15.0)
    assert info["action_was_projected"]


def test_battery_cannot_export_and_grid_modes_are_exclusive():
    env = BatteryEnvironment(make_data([20.0], [2.0]))
    _, _, _, _, info = env.step(-5.0)

    assert info["discharge_kw"] == 0.0
    assert info["battery_export_kw"] == 0.0
    assert info["grid_export_kw"] == pytest.approx(10.0)
    assert info["curtailment_kw"] == pytest.approx(8.0)
    assert info["grid_import_kw"] == 0.0
    assert info["grid_mode_violation_kw"] == 0.0


def test_observation_exposes_forecasts_not_future_actuals():
    data = make_data([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    changed = data.copy()
    changed.loc[1:, ["pv_kw", "load_kw"]] = [[9.0, 8.0], [7.0, 6.0]]

    observation, _ = BatteryEnvironment(data, forecast_horizon=2).reset()
    changed_observation, _ = BatteryEnvironment(
        changed, forecast_horizon=2
    ).reset()

    assert observation.as_array().shape == (19,)
    assert observation.as_array().tolist() == changed_observation.as_array().tolist()
    assert observation.forecasts[0].pv_kw == 2.0
    assert observation.forecasts[0].load_kw == 3.0


def test_terminal_target_is_a_reward_penalty_not_a_physical_guarantee():
    config = BatterySystemConfig(terminal_soc=0.60)
    env = BatteryEnvironment(
        make_data([0.0], [0.0]),
        config,
        terminal_soc_penalty_per_kwh=1.0,
    )
    observation, reward, terminated, truncated, info = env.step(0.0)

    assert terminated and not truncated
    assert reward == pytest.approx(-2.0)
    assert info["terminal_soc_deviation_kwh"] == pytest.approx(-2.0)
    assert not info["terminal_soc_met"]
    assert not observation.current_interval_available
    with pytest.raises(RuntimeError, match="Episode is complete"):
        env.step(0.0)


def test_irregular_interval_spacing_is_rejected():
    data = make_data([0.0, 0.0], [1.0, 1.0])
    data["hour"] = [0.0, 2.0]
    with pytest.raises(ValueError, match="hour intervals"):
        BatteryEnvironment(data)
