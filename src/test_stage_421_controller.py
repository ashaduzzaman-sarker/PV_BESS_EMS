"""Stage 4.21A: pilot-test the new heuristic on Scenario 01 only.

Run from project root:
    python src/test_stage_421_controller.py
This runs 3 forecast conditions x 3 reserve policies = 9 heuristic tests.
It does not run MPC or the 360-experiment study.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ems_optimizer import PARAMS
from forecast_aware_rule_based_ems_v2 import run_forecast_aware_ems_v2

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_418"
OUTPUT_DIR = ROOT / "results" / "stage_421_pilot"
CONDITIONS = ["perfect", "moderate", "severe"]
RESERVES = [0.20, 0.30, 0.40]
HORIZON = 12
TOL = 1e-6


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries, validations = [], []

    for condition in CONDITIONS:
        path = INPUT_DIR / "scenario_01" / f"{condition}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required Stage 4.18 input not found: {path}")
        df = pd.read_csv(path)
        if len(df) != 168:
            raise ValueError(f"Expected 168 hourly rows in {path}; found {len(df)}")
        if "data_status" in df and not (df["data_status"] == "SYNTHETIC_EXPERIMENTAL").all():
            raise ValueError(f"Unexpected data_status in {path}")

        for reserve in RESERVES:
            p = PARAMS.copy()
            p["minimum_soc"] = reserve
            dispatch, summary = run_forecast_aware_ems_v2(df, p, horizon=HORIZON)

            dt = p["time_step_hours"]
            energy_balance = (
                dispatch["pv_to_load_kw"] + dispatch["battery_to_load_kw"]
                + dispatch["grid_to_load_kw"] - dispatch["load_kw"]
            )
            pv_balance = (
                dispatch["pv_to_load_kw"] + dispatch["pv_charge_kw"]
                + dispatch["grid_export_kw"] + dispatch["curtailment_kw"]
                - dispatch["pv_kw"]
            )
            battery_balance = (
                dispatch["battery_energy_end_kwh"]
                - dispatch["battery_energy_start_kwh"]
                - p["charge_efficiency"] * dispatch["charge_kw"] * dt
                + dispatch["discharge_kw"] / p["discharge_efficiency"] * dt
            )
            checks = {
                "rows_168": len(dispatch) == 168,
                "soc_bounds": bool((dispatch["soc_end_pct"] >= reserve * 100 - TOL).all()
                                   and (dispatch["soc_end_pct"] <= p["maximum_soc"] * 100 + TOL).all()),
                "grid_import_limit": bool((dispatch["grid_import_kw"] <= p["grid_import_limit_kw"] + TOL).all()),
                "grid_export_limit": bool((dispatch["grid_export_kw"] <= p["grid_export_limit_kw"] + TOL).all()),
                "no_simultaneous_battery_modes": bool(~((dispatch["charge_kw"] > TOL) & (dispatch["discharge_kw"] > TOL)).any()),
                "no_battery_export": bool((dispatch["battery_export_kw"].abs() <= TOL).all()),
                "power_balance": float(energy_balance.abs().max()) <= TOL,
                "pv_allocation": float(pv_balance.abs().max()) <= TOL,
                "battery_energy_balance": float(battery_balance.abs().max()) <= TOL,
            }
            physical_pass = all(checks.values())
            summary_row = {
                "scenario_id": 1,
                "forecast_condition": condition,
                "minimum_soc_pct": reserve * 100,
                "controller": "Forecast-aware rule-based v2",
                "prediction_horizon_hours": HORIZON,
                "data_status": "SYNTHETIC_EXPERIMENTAL",
                "realized_operating_cost": float((dispatch.grid_import_kw * df.buy_price - dispatch.grid_export_kw * df.sell_price).sum() * dt
                    + p["battery_throughput_cost"] * (dispatch.charge_kw + dispatch.discharge_kw).sum() * dt
                    + p["curtailment_cost"] * dispatch.curtailment_kw.sum() * dt),
                "grid_import_kwh": float(dispatch.grid_import_kw.sum() * dt),
                "grid_export_kwh": float(dispatch.grid_export_kw.sum() * dt),
                "battery_throughput_kwh": float((dispatch.charge_kw + dispatch.discharge_kw).sum() * dt),
                "terminal_soc_pct": summary["terminal_soc_pct"],
                "terminal_soc_target_pct": summary["terminal_soc_target_pct"],
                "terminal_soc_deviation_pp": summary["terminal_soc_deviation_pp"],
                "terminal_soc_met": summary["terminal_soc_met"],
                "physical_validation_passed": physical_pass,
            }
            summaries.append(summary_row)
            validations.append({
                "scenario_id": 1, "forecast_condition": condition,
                "minimum_soc_pct": reserve * 100,
                **checks, "physical_validation_passed": physical_pass,
                "terminal_soc_met": summary["terminal_soc_met"],
            })
            case_dir = OUTPUT_DIR / condition / f"minimum_soc_{int(reserve * 100)}"
            case_dir.mkdir(parents=True, exist_ok=True)
            dispatch.to_csv(case_dir / "dispatch.csv", index=False)

    summary_df = pd.DataFrame(summaries)
    validation_df = pd.DataFrame(validations)
    summary_df.to_csv(OUTPUT_DIR / "pilot_summary.csv", index=False)
    validation_df.to_csv(OUTPUT_DIR / "pilot_validation.csv", index=False)
    print("\nSTAGE 4.21A PILOT COMPLETED")
    print(f"Experiments: {len(summary_df)}/9")
    print(f"Physical validations passed: {int(validation_df.physical_validation_passed.sum())}/9")
    print(f"Terminal SOC targets met: {int(validation_df.terminal_soc_met.sum())}/9")
    print(f"Output: {OUTPUT_DIR}")
    print("\nPILOT SUMMARY")
    print(summary_df[["forecast_condition", "minimum_soc_pct", "realized_operating_cost",
                      "terminal_soc_pct", "terminal_soc_deviation_pp",
                      "physical_validation_passed", "terminal_soc_met"]].to_string(index=False))
    if not validation_df.physical_validation_passed.all():
        raise RuntimeError("One or more pilot runs failed physical validation. Do not proceed to Stage 4.21B.")


if __name__ == "__main__":
    main()
