import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from battery_environment import BatterySystemConfig
from metaheuristic_optimizers import (
    ScheduleEvaluator,
    evaluate_schedule,
    genetic_search,
    particle_swarm_search,
)


def make_data():
    return pd.DataFrame({
        "hour": range(4),
        "pv_kw": [10.0, 0.0, 0.0, 0.0],
        "load_kw": [0.0, 0.0, 0.0, 5.0],
        "buy_price": [0.20, 0.20, 0.20, 0.20],
        "sell_price": [0.05, 0.05, 0.05, 0.05],
        "pv_forecast_kw": [10.0, 0.0, 0.0, 0.0],
        "load_forecast_kw": [0.0, 0.0, 0.0, 5.0],
        "buy_price_forecast": [0.20, 0.20, 0.20, 0.20],
        "sell_price_forecast": [0.05, 0.05, 0.05, 0.05],
    })


def test_last_action_repair_enforces_terminal_target_when_reachable():
    result = evaluate_schedule(
        np.array([2.0, 0.0, 0.0]),
        make_data(),
        BatterySystemConfig(),
    )

    assert result.feasible
    assert result.terminal_soc_pct == pytest.approx(50.0)
    assert result.actions_kw[-1] == pytest.approx(-1.805)


def test_reused_schedule_evaluator_resets_environment_between_candidates():
    evaluator = ScheduleEvaluator(make_data(), BatterySystemConfig())
    actions = np.array([2.0, 0.0, 0.0])

    first = evaluator.evaluate(actions)
    second = evaluator.evaluate(actions)

    assert first.feasible and second.feasible
    assert second.actions_kw == first.actions_kw
    assert second.operating_cost == pytest.approx(first.operating_cost)
    assert second.terminal_soc_pct == pytest.approx(first.terminal_soc_pct)


@pytest.mark.parametrize("search", [genetic_search, particle_swarm_search])
def test_metaheuristics_are_seed_reproducible(search):
    kwargs = {
        "data": make_data(),
        "config": BatterySystemConfig(),
        "seed": 123,
        "population_size": 6,
        "generations": 3 if search is genetic_search else None,
        "iterations": 3 if search is particle_swarm_search else None,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    first, first_history, first_count = search(**kwargs)
    second, second_history, second_count = search(**kwargs)

    assert first.feasible
    assert first.actions_kw == second.actions_kw
    assert first.operating_cost == pytest.approx(second.operating_cost)
    assert first_history == second_history
    assert first_count == second_count == 24
