"""Small deterministic tests for Stage 4.21A.1 EMS v3.1."""
import numpy as np
import pandas as pd

from forecast_aware_rule_based_ems_v2 import run_forecast_aware_ems_v2
from forecast_aware_rule_based_ems_v3 import run_forecast_aware_ems_v3
from forecast_aware_rule_based_ems_v3_1 import (
    _robust_forecast_discharge_opportunity,
    run_forecast_aware_ems_v3_1,
)


def base_params():
    return {
        "battery_capacity_kwh": 20.0,
        "time_step_hours": 1.0,
        "max_charge_kw": 5.0,
        "max_discharge_kw": 5.0,
        "grid_import_limit_kw": 10.0,
        "grid_export_limit_kw": 10.0,
        "minimum_soc": 0.20,
        "initial_soc": 0.50,
        "maximum_soc": 0.80,
        "terminal_soc": 0.50,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "terminal_error_window": 24,
        "terminal_error_quantile": 0.10,
        "terminal_min_error_samples": 3,
    }


def sample_frame(n=8):
    return pd.DataFrame({
        "hour": np.arange(n),
        "pv_kw": [0.0] * n,
        "load_kw": [2.0] * n,
        "buy_price": [0.2] * n,
        "sell_price": [0.05] * n,
        "pv_forecast_kw": [0.0] * n,
        "load_forecast_kw": [2.5] * n,
        "buy_price_forecast": [0.2] * n,
        "sell_price_forecast": [0.05] * n,
    })


def test_historical_quantile_is_nonpositive_and_causal():
    df = sample_frame(5)
    p = base_params()
    opp, q, calibrated, n = _robust_forecast_discharge_opportunity(
        df, current_t=2, start=3, stop=5, p=p
    )
    assert calibrated and n == 3
    assert q <= 0
    assert opp < (2 * 2.5 / 0.95)


def test_no_calibration_before_minimum_samples():
    df = sample_frame(5)
    p = base_params()
    p["terminal_min_error_samples"] = 4
    _, q, calibrated, n = _robust_forecast_discharge_opportunity(
        df, current_t=1, start=2, stop=5, p=p
    )
    assert not calibrated
    assert q == 0.0
    assert n == 2


def test_full_controller_physical_residuals():
    df = sample_frame(8)
    p = base_params()
    out, summary = run_forecast_aware_ems_v3_1(df, p, horizon=3)
    assert len(out) == len(df)
    assert summary["controller"].endswith("v3.1")
    assert summary["maximum_power_balance_error_kw"] < 1e-8
    assert summary["maximum_pv_allocation_error_kw"] < 1e-8
    assert summary["maximum_battery_energy_error_kwh"] < 1e-8
    assert (out["soc_end_pct"] >= 20.0 - 1e-8).all()
    assert (out["soc_end_pct"] <= 80.0 + 1e-8).all()
    assert (out["battery_export_kw"] == 0.0).all()
    assert not ((out["charge_kw"] > 1e-9) & (out["discharge_kw"] > 1e-9)).any()


def test_forecast_aware_controllers_do_not_use_future_actual_data():
    df = sample_frame(8)
    changed = df.copy()
    changed.loc[5:, "pv_kw"] = 7.0
    changed.loc[5:, "load_kw"] = 1.0
    p = base_params()
    dispatch_columns = [
        "charge_kw", "discharge_kw", "grid_import_kw",
        "grid_export_kw", "soc_end_pct",
    ]

    controllers = (
        run_forecast_aware_ems_v2,
        run_forecast_aware_ems_v3,
        run_forecast_aware_ems_v3_1,
    )
    for controller in controllers:
        original, _ = controller(df, p)
        perturbed, _ = controller(changed, p)
        pd.testing.assert_frame_equal(
            original.loc[:4, dispatch_columns],
            perturbed.loc[:4, dispatch_columns],
        )


if __name__ == "__main__":
    test_historical_quantile_is_nonpositive_and_causal()
    test_no_calibration_before_minimum_samples()
    test_full_controller_physical_residuals()
    test_forecast_aware_controllers_do_not_use_future_actual_data()
    print("All v3.1 tests passed.")
