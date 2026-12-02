import sys
from pathlib import Path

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


def test_initial_soc_respected():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    assert abs(
        results["soc_start_pct"].iloc[0] - 50
    ) < 1e-5


def test_soc_limits_respected():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    assert results["soc_end_pct"].min() >= 20 - 1e-5
    assert results["soc_end_pct"].max() <= 90 + 1e-5


def test_terminal_soc_respected():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    assert abs(summary["terminal_soc_pct"] - 50) < 1e-5


def test_charge_discharge_limits():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    assert results["charge_kw"].max() <= 5 + 1e-5
    assert results["discharge_kw"].max() <= 5 + 1e-5


def test_no_simultaneous_charge_discharge():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    simultaneous = (
        (results["charge_kw"] > 1e-5)
        & (results["discharge_kw"] > 1e-5)
    )

    assert not simultaneous.any()


def test_power_balance():
    data = make_data()
    results, summary = optimize_ems(data, PARAMS)

    assert (
        results["power_balance_residual_kw"].abs().max()
        < 1e-5
    )


def test_initial_soc_above_maximum_rejected():
    data = make_data()
    params = PARAMS.copy()
    params["initial_soc"] = 0.95

    with pytest.raises(ValueError):
        optimize_ems(data, params)


def test_terminal_soc_above_maximum_rejected():
    data = make_data()
    params = PARAMS.copy()
    params["terminal_soc"] = 0.95

    with pytest.raises(ValueError):
        optimize_ems(data, params)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
