import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze_terminal_penalty_sensitivity import calculate_penalty_sensitivity
from rl_scenario_split import load_scenario_split


ROOT = Path(__file__).resolve().parents[1]


def test_scenario_split_groups_all_scenarios_without_leakage():
    split = load_scenario_split(ROOT / "configs" / "rl_scenario_split.json")

    permutation = np.random.default_rng(split["split_seed"]).permutation(
        range(2, 21)
    )
    assert split["development"] == [1]
    assert split["train"] == sorted(map(int, permutation[:11]))
    assert split["validation"] == sorted(map(int, permutation[11:15]))
    assert split["test"] == sorted(map(int, permutation[15:]))
    assert len(split["train"]) == 11
    assert len(split["validation"]) == 4
    assert len(split["test"]) == 4
    assert set(split["development"]).isdisjoint(split["train"])
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["validation"]).isdisjoint(split["test"])


def test_scenario_split_rejects_cross_partition_overlap(tmp_path):
    split = json.loads(
        (ROOT / "configs" / "rl_scenario_split.json").read_text(encoding="utf-8")
    )
    split["validation"][0] = split["train"][0]
    path = tmp_path / "overlapping_split.json"
    path.write_text(json.dumps(split), encoding="utf-8")

    with pytest.raises(ValueError, match="multiple partitions"):
        load_scenario_split(path)


def test_penalty_sensitivity_revalues_terminal_deviation_without_replaying_policy():
    summary = pd.DataFrame([
        {
            "scenario_id": 1,
            "forecast_condition": "moderate",
            "minimum_soc_pct": 20.0,
            "controller": "v2",
            "run_status": "completed",
            "data_status": "SYNTHETIC_EXPERIMENTAL",
            "realized_operating_cost": 40.0,
            "terminal_soc_deviation_pp": 1.0,
            "terminal_soc_tolerance_pp": 0.01,
            "parameter_configuration_json": '{"battery_capacity_kwh":20}',
            "physical_validation_passed": True,
        },
        {
            "scenario_id": 1,
            "forecast_condition": "moderate",
            "minimum_soc_pct": 20.0,
            "controller": "v3_1",
            "run_status": "completed",
            "data_status": "SYNTHETIC_EXPERIMENTAL",
            "realized_operating_cost": 42.0,
            "terminal_soc_deviation_pp": 0.0,
            "terminal_soc_tolerance_pp": 0.01,
            "parameter_configuration_json": '{"battery_capacity_kwh":20}',
            "physical_validation_passed": True,
        },
    ])

    per_run, aggregate = calculate_penalty_sensitivity(summary, [0.0, 2.0])
    v2 = per_run[
        (per_run["controller"] == "v2")
        & (per_run["penalty_weight_cost_units_per_kwh"] == 2.0)
    ].iloc[0]
    v3_1 = per_run[
        (per_run["controller"] == "v3_1")
        & (per_run["penalty_weight_cost_units_per_kwh"] == 2.0)
    ].iloc[0]

    assert v2["terminal_deviation_kwh"] == pytest.approx(0.2)
    assert v2["terminal_penalty_cost_units"] == pytest.approx(0.4)
    assert v3_1["terminal_penalty_cost_units"] == pytest.approx(0.0)
    assert len(aggregate) == 4


def test_penalty_sensitivity_rejects_failed_physical_validation():
    summary = pd.DataFrame([{
        "scenario_id": 1,
        "forecast_condition": "moderate",
        "minimum_soc_pct": 20.0,
        "controller": "v2",
        "run_status": "completed",
        "data_status": "SYNTHETIC_EXPERIMENTAL",
        "realized_operating_cost": 40.0,
        "terminal_soc_deviation_pp": 0.0,
        "terminal_soc_tolerance_pp": 0.01,
        "parameter_configuration_json": '{"battery_capacity_kwh":20}',
        "physical_validation_passed": False,
    }])

    with pytest.raises(ValueError, match="physically invalid"):
        calculate_penalty_sensitivity(summary, [1.0])
