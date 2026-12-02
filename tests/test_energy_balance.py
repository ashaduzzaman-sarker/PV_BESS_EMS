
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from ems_optimizer import optimize_ems, PARAMS


def make_data():
    return pd.DataFrame({
        "hour": [0, 1, 2, 3],
        "pv_kw": [0, 8, 10, 0],
        "load_kw": [4, 4, 4, 4],
        "buy_price": [0.20, 0.20, 0.20, 0.20],
        "sell_price": [0.05, 0.05, 0.05, 0.05]
    })


@pytest.fixture
def solution():
    data = make_data()
    params = PARAMS.copy()

    results, summary = optimize_ems(data, params)

    return data, params, results, summary


def test_independent_pv_allocation(solution):
    data, params, results, summary = solution

    residual = (
        data["pv_kw"].to_numpy()
        - results["pv_used_kw"].to_numpy()
        - results["curtailment_kw"].to_numpy()
    )

    assert np.max(np.abs(residual)) < 1e-5


def test_independent_ac_power_balance(solution):
    data, params, results, summary = solution

    residual = (
        results["pv_used_kw"].to_numpy()
        + results["discharge_kw"].to_numpy()
        + results["grid_import_kw"].to_numpy()
        - data["load_kw"].to_numpy()
        - results["charge_kw"].to_numpy()
        - results["grid_export_kw"].to_numpy()
    )

    assert np.max(np.abs(residual)) < 1e-5


def test_independent_battery_energy_balance(solution):
    data, params, results, summary = solution

    capacity = params["battery_capacity_kwh"]
    dt = params["time_step_hours"]

    energy_start = (
        results["soc_start_pct"].to_numpy()
        / 100 * capacity
    )

    energy_end = (
        results["soc_end_pct"].to_numpy()
        / 100 * capacity
    )

    expected_change = dt * (
        params["charge_efficiency"]
        * results["charge_kw"].to_numpy()
        -
        results["discharge_kw"].to_numpy()
        / params["discharge_efficiency"]
    )

    actual_change = energy_end - energy_start

    residual = actual_change - expected_change

    assert np.max(np.abs(residual)) < 1e-5


def test_no_simultaneous_grid_import_export(solution):
    data, params, results, summary = solution

    simultaneous = (
        (results["grid_import_kw"] > 1e-5)
        & (results["grid_export_kw"] > 1e-5)
    )

    assert not simultaneous.any()


def test_energy_values_nonnegative(solution):
    data, params, results, summary = solution

    nonnegative_columns = [
        "pv_used_kw",
        "curtailment_kw",
        "charge_kw",
        "discharge_kw",
        "grid_import_kw",
        "grid_export_kw"
    ]

    for col in nonnegative_columns:
        assert (results[col] >= -1e-5).all()


def test_total_battery_energy_change(solution):
    data, params, results, summary = solution

    capacity = params["battery_capacity_kwh"]

    initial_energy = (
        params["initial_soc"] * capacity
    )

    terminal_energy = (
        params["terminal_soc"] * capacity
    )

    dt = params["time_step_hours"]

    calculated_change = dt * (
        params["charge_efficiency"]
        * results["charge_kw"].sum()
        -
        results["discharge_kw"].sum()
        / params["discharge_efficiency"]
    )

    expected_change = terminal_energy - initial_energy

    assert abs(calculated_change - expected_change) < 1e-5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
