import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_stage_421B_comparison import (
    _controller_parameters,
    _metrics,
    _paired_case_row,
    load_scenario,
    run_controller,
    validate_dispatch,
)


def _case(terminal_met, cost):
    return pd.Series({
        "physical_validation_passed": True,
        "terminal_soc_met": terminal_met,
        "realized_operating_cost": cost,
        "grid_import_kwh": 10.0,
        "grid_export_kwh": 1.0,
        "battery_throughput_kwh": 5.0,
        "terminal_soc_deviation_pp": 0.02 if not terminal_met else 0.0,
        "pv_utilization_pct": 90.0,
        "grid_to_load_share_pct": 30.0,
    })


def test_cost_delta_is_not_eligible_when_either_terminal_target_is_missed():
    row = _paired_case_row(
        1, "moderate", 20, _case(False, 10.0), _case(True, 9.0)
    )

    assert row["cost_comparison_eligible"] is False
    assert np.isnan(row["eligible_cost_delta_v3_1_minus_v2_usd"])
    assert row["raw_cost_delta_v3_1_minus_v2_usd"] == -1.0
    assert row["terminal_success_delta_v3_1_minus_v2"] == 1


def test_cost_delta_is_eligible_for_physically_valid_target_matched_pair():
    row = _paired_case_row(
        2, "perfect", 30, _case(True, 10.0), _case(True, 9.5)
    )

    assert row["cost_comparison_eligible"] is True
    assert row["eligible_cost_delta_v3_1_minus_v2_usd"] == -0.5


def test_cost_delta_is_not_eligible_when_physical_validation_fails():
    v2 = _case(True, 10.0)
    v31 = _case(True, 9.0)
    v31["physical_validation_passed"] = False

    row = _paired_case_row(3, "severe", 40, v2, v31)

    assert row["both_physical_validations_passed"] is False
    assert row["cost_comparison_eligible"] is False
    assert np.isnan(row["eligible_cost_delta_v3_1_minus_v2_usd"])


def test_perfect_forecast_metrics_and_reserve_policy_are_distinct():
    data = load_scenario(1)[0]["perfect"]
    params = _controller_parameters(0.20, "v2")
    dispatch, controller_summary = run_controller("v2", data, params)
    validation = validate_dispatch(dispatch, data, params)
    metrics = _metrics(dispatch, data, params, controller_summary, validation)

    assert validation["physical_validation_passed"]
    assert metrics["net_load_forecast_mae_kw"] == 0.0
    assert "minimum_soc_pct" not in metrics
    assert metrics["minimum_observed_soc_pct"] >= 20.0
