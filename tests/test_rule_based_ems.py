import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from rule_based_ems import run_rule_based_ems
from ems_optimizer import PARAMS


def make_data():
    return pd.DataFrame({
        "hour": [0, 1, 2, 3, 4, 5],
        "pv_kw": [0, 8, 10, 0, 0, 5],
        "load_kw": [4, 4, 4, 4, 4, 3],
        "buy_price": [0.20] * 6,
        "sell_price": [0.05] * 6
    })


@pytest.fixture
def solution():
    return run_rule_based_ems(
        make_data(),
        PARAMS.copy()
    )


def test_rule_based_soc_limits(solution):
    results, summary = solution

    assert summary["minimum_soc_pct"] >= 20 - 1e-5
    assert summary["maximum_soc_pct"] <= 90 + 1e-5


def test_rule_based_charge_limit(solution):
    results, summary = solution

    assert results["charge_kw"].max() <= 5 + 1e-5


def test_rule_based_discharge_limit(solution):
    results, summary = solution

    assert results["discharge_kw"].max() <= 5 + 1e-5


def test_rule_based_no_simultaneous_battery_operation(solution):
    results, summary = solution

    simultaneous = (
        (results["charge_kw"] > 1e-5)
        & (results["discharge_kw"] > 1e-5)
    )

    assert not simultaneous.any()


def test_rule_based_power_balance(solution):
    results, summary = solution

    assert (
        results["power_balance_residual_kw"].abs().max()
        < 1e-5
    )


def test_rule_based_pv_allocation(solution):
    results, summary = solution

    assert (
        results["pv_allocation_residual_kw"].abs().max()
        < 1e-5
    )


def test_rule_based_battery_energy_balance(solution):
    results, summary = solution

    assert (
        results["battery_energy_residual_kwh"].abs().max()
        < 1e-5
    )


def test_rule_based_results_are_finite(solution):
    results, summary = solution

    numeric_results = results.select_dtypes(include=[np.number])

    assert np.isfinite(numeric_results.to_numpy()).all()


def test_pv_exactly_equals_load():
    data = pd.DataFrame({
        "hour": [0],
        "pv_kw": [5.0],
        "load_kw": [5.0],
        "buy_price": [0.20],
        "sell_price": [0.05]
    })

    results, summary = run_rule_based_ems(
        data,
        PARAMS.copy()
    )

    row = results.iloc[0]

    assert row["pv_used_kw"] == pytest.approx(5.0)
    assert row["charge_kw"] == pytest.approx(0.0)
    assert row["discharge_kw"] == pytest.approx(0.0)
    assert row["grid_import_kw"] == pytest.approx(0.0)
    assert row["grid_export_kw"] == pytest.approx(0.0)
    assert row["curtailment_kw"] == pytest.approx(0.0)

    assert abs(row["power_balance_residual_kw"]) < 1e-5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
