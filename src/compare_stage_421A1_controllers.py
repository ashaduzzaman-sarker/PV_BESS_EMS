"""Reproduce the nine-case Stage 4.21A.1 comparison for v2, v3, and v3.1."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ems_optimizer import PARAMS
from forecast_aware_rule_based_ems_v2 import run_forecast_aware_ems_v2
from forecast_aware_rule_based_ems_v3 import run_forecast_aware_ems_v3
from forecast_aware_rule_based_ems_v3_1 import run_forecast_aware_ems_v3_1


INPUT_DIR = ROOT / "data" / "forecasts" / "stage_418" / "scenario_01"
OUTPUT_DIR = ROOT / "results" / "stage_421A1_v2_v3_v3_1_comparison"
CONDITIONS = ["perfect", "moderate", "severe"]
RESERVES = [0.20, 0.30, 0.40]
HORIZON = 12
TERMINAL_TOLERANCE_PP = 0.01
PHYSICAL_TOLERANCE = 1e-6
CONTROLLERS = ["v2", "v3", "v3_1"]
DISPATCH_COLUMNS = [
    "hour", "pv_kw", "load_kw", "pv_to_load_kw", "pv_charge_kw",
    "grid_charge_kw", "battery_to_load_kw", "grid_to_load_kw",
    "charge_kw", "discharge_kw", "grid_import_kw", "grid_export_kw",
    "curtailment_kw", "battery_export_kw", "soc_start_pct", "soc_end_pct",
    "battery_energy_start_kwh", "battery_energy_end_kwh",
]
CONFIGURATION_KEYS = [
    "battery_capacity_kwh", "initial_soc", "minimum_soc", "maximum_soc",
    "terminal_soc", "max_charge_kw", "max_discharge_kw",
    "charge_efficiency", "discharge_efficiency", "grid_import_limit_kw",
    "grid_export_limit_kw", "battery_throughput_cost", "curtailment_cost",
    "time_step_hours",
]
V3_1_PARAMETERS = {
    "terminal_error_window": 24,
    "terminal_error_quantile": 0.10,
    "terminal_min_error_samples": 6,
}


def validate_dispatch(dispatch, data, params):
    missing = [column for column in DISPATCH_COLUMNS if column not in dispatch.columns]
    if missing:
        return {
            "physical_validation_passed": False,
            "validation_errors": f"Missing dispatch columns: {missing}",
        }

    checks = {
        "rows_match": len(dispatch) == len(data) == 168,
        "numeric_outputs_finite": bool(np.isfinite(
            dispatch[DISPATCH_COLUMNS].to_numpy(dtype=float)
        ).all()),
    }
    if not all(checks.values()):
        checks.update({
            "hour_alignment": False,
            "initial_soc": False,
            "soc_continuity": False,
            "soc_bounds": False,
            "battery_power_limits": False,
            "grid_limits": False,
            "nonnegative_energy_flows": False,
            "no_simultaneous_battery_modes": False,
            "no_simultaneous_grid_modes": False,
            "no_battery_export": False,
            "grid_import_composition": False,
            "load_balance": False,
            "pv_allocation": False,
            "battery_energy_balance": False,
            "aggregate_power_balance": False,
        })
    else:
        checks["hour_alignment"] = bool(np.allclose(
            dispatch["hour"].to_numpy(dtype=float),
            data["hour"].to_numpy(dtype=float),
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        ))
        checks["initial_soc"] = abs(
            float(dispatch["soc_start_pct"].iloc[0])
            - 100 * float(params["initial_soc"])
        ) <= PHYSICAL_TOLERANCE
        checks["soc_continuity"] = bool(np.allclose(
            dispatch["soc_start_pct"].to_numpy(dtype=float)[1:],
            dispatch["soc_end_pct"].to_numpy(dtype=float)[:-1],
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        ))
        soc_values = np.concatenate([
            dispatch["soc_start_pct"].to_numpy(dtype=float),
            dispatch["soc_end_pct"].to_numpy(dtype=float),
        ])
        checks["soc_bounds"] = bool(
            soc_values.min() >= 100 * float(params["minimum_soc"]) - PHYSICAL_TOLERANCE
            and soc_values.max() <= 100 * float(params["maximum_soc"]) + PHYSICAL_TOLERANCE
        )
        checks["battery_power_limits"] = bool(
            dispatch["charge_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["discharge_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["charge_kw"].max() <= float(params["max_charge_kw"]) + PHYSICAL_TOLERANCE
            and dispatch["discharge_kw"].max() <= float(params["max_discharge_kw"]) + PHYSICAL_TOLERANCE
        )
        checks["grid_limits"] = bool(
            dispatch["grid_import_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["grid_export_kw"].min() >= -PHYSICAL_TOLERANCE
            and dispatch["grid_import_kw"].max() <= float(params["grid_import_limit_kw"]) + PHYSICAL_TOLERANCE
            and dispatch["grid_export_kw"].max() <= float(params["grid_export_limit_kw"]) + PHYSICAL_TOLERANCE
        )
        flow_columns = [
            "pv_to_load_kw", "pv_charge_kw", "grid_charge_kw",
            "battery_to_load_kw", "grid_to_load_kw", "charge_kw",
            "discharge_kw", "grid_import_kw", "grid_export_kw",
            "curtailment_kw", "battery_export_kw",
        ]
        checks["nonnegative_energy_flows"] = bool(
            (dispatch[flow_columns] >= -PHYSICAL_TOLERANCE).all().all()
        )
        checks["no_simultaneous_battery_modes"] = not bool((
            (dispatch["charge_kw"] > PHYSICAL_TOLERANCE)
            & (dispatch["discharge_kw"] > PHYSICAL_TOLERANCE)
        ).any())
        checks["no_simultaneous_grid_modes"] = not bool((
            (dispatch["grid_import_kw"] > PHYSICAL_TOLERANCE)
            & (dispatch["grid_export_kw"] > PHYSICAL_TOLERANCE)
        ).any())
        checks["no_battery_export"] = bool(
            dispatch["battery_export_kw"].abs().max() <= PHYSICAL_TOLERANCE
        )
        checks["grid_import_composition"] = bool(np.allclose(
            dispatch["grid_import_kw"].to_numpy(dtype=float),
            (
                dispatch["grid_to_load_kw"]
                + dispatch["grid_charge_kw"]
            ).to_numpy(dtype=float),
            atol=PHYSICAL_TOLERANCE,
            rtol=0,
        ))

        load_residual = (
            dispatch["pv_to_load_kw"]
            + dispatch["battery_to_load_kw"]
            + dispatch["grid_to_load_kw"]
            - data["load_kw"].to_numpy(dtype=float)
        )
        pv_residual = (
            dispatch["pv_to_load_kw"]
            + dispatch["pv_charge_kw"]
            + dispatch["grid_export_kw"]
            + dispatch["curtailment_kw"]
            - data["pv_kw"].to_numpy(dtype=float)
        )
        dt = float(params["time_step_hours"])
        battery_residual = (
            dispatch["battery_energy_end_kwh"]
            - dispatch["battery_energy_start_kwh"]
            - float(params["charge_efficiency"]) * dispatch["charge_kw"] * dt
            + dispatch["discharge_kw"] / float(params["discharge_efficiency"]) * dt
        )
        aggregate_residual = (
            dispatch["pv_to_load_kw"]
            + dispatch["pv_charge_kw"]
            + dispatch["grid_export_kw"]
            + dispatch["battery_to_load_kw"]
            + dispatch["grid_to_load_kw"]
            + dispatch["grid_charge_kw"]
            - data["load_kw"].to_numpy(dtype=float)
            - dispatch["charge_kw"]
            - dispatch["grid_export_kw"]
        )
        checks["load_balance"] = float(load_residual.abs().max()) <= PHYSICAL_TOLERANCE
        checks["pv_allocation"] = float(pv_residual.abs().max()) <= PHYSICAL_TOLERANCE
        checks["battery_energy_balance"] = float(
            battery_residual.abs().max()
        ) <= PHYSICAL_TOLERANCE
        checks["aggregate_power_balance"] = float(
            aggregate_residual.abs().max()
        ) <= PHYSICAL_TOLERANCE

    errors = [name for name, result in checks.items() if result is False]
    return {
        **checks,
        "physical_validation_passed": not errors,
        "validation_errors": "; ".join(errors),
    }


def calculate_metrics(dispatch, data, params, controller_summary):
    dt = float(params["time_step_hours"])
    imports = dispatch["grid_import_kw"].to_numpy(dtype=float)
    exports = dispatch["grid_export_kw"].to_numpy(dtype=float)
    charge = dispatch["charge_kw"].to_numpy(dtype=float)
    discharge = dispatch["discharge_kw"].to_numpy(dtype=float)
    curtailment = dispatch["curtailment_kw"].to_numpy(dtype=float)
    target_soc = 100 * float(params["terminal_soc"])
    terminal_soc = float(dispatch["soc_end_pct"].iloc[-1])

    cost = (
        imports * data["buy_price"].to_numpy(dtype=float)
        - exports * data["sell_price"].to_numpy(dtype=float)
        + float(params["battery_throughput_cost"]) * (charge + discharge)
        + float(params["curtailment_cost"]) * curtailment
    ).sum() * dt
    calibration_available = (
        int(dispatch["terminal_calibration_available"].sum())
        if "terminal_calibration_available" in dispatch.columns else np.nan
    )
    calibration_rate = (
        float(calibration_available / len(dispatch))
        if np.isfinite(calibration_available) else np.nan
    )
    error_quantiles = (
        dispatch["terminal_error_quantile_kw"].dropna()
        if "terminal_error_quantile_kw" in dispatch.columns else pd.Series(dtype=float)
    )
    soc_values = np.concatenate([
        dispatch["soc_start_pct"].to_numpy(dtype=float),
        dispatch["soc_end_pct"].to_numpy(dtype=float),
    ])
    terminal_met = abs(terminal_soc - target_soc) <= TERMINAL_TOLERANCE_PP

    return {
        "realized_operating_cost": float(cost),
        "grid_import_kwh": float(imports.sum() * dt),
        "grid_export_kwh": float(exports.sum() * dt),
        "battery_charge_kwh": float(charge.sum() * dt),
        "battery_discharge_kwh": float(discharge.sum() * dt),
        "battery_throughput_kwh": float((charge + discharge).sum() * dt),
        "minimum_soc_pct": float(soc_values.min()),
        "maximum_soc_pct": float(soc_values.max()),
        "terminal_soc_pct": terminal_soc,
        "terminal_soc_target_pct": target_soc,
        "terminal_soc_error_pp": terminal_soc - target_soc,
        "terminal_soc_deviation_pp": abs(terminal_soc - target_soc),
        "terminal_soc_met": terminal_met,
        "terminal_infeasibility_flag": not terminal_met,
        "max_power_balance_residual_kw": float(
            dispatch["power_balance_residual_kw"].abs().max()
        ),
        "max_pv_balance_residual_kw": float(
            dispatch["pv_allocation_residual_kw"].abs().max()
        ),
        "max_battery_energy_residual_kwh": float(
            dispatch["battery_energy_residual_kwh"].abs().max()
        ),
        "battery_to_grid_export_kwh": float(
            (dispatch["battery_export_kw"] * dt).sum()
        ),
        "simultaneous_charge_discharge_intervals": int(
            ((charge > PHYSICAL_TOLERANCE)
             & (discharge > PHYSICAL_TOLERANCE)).sum()
        ),
        "terminal_calibration_available_intervals": calibration_available,
        "terminal_calibration_available_rate": calibration_rate,
        "terminal_error_quantile_kw_min": (
            float(error_quantiles.min()) if len(error_quantiles) else np.nan
        ),
        "terminal_error_quantile_kw_max": (
            float(error_quantiles.max()) if len(error_quantiles) else np.nan
        ),
        "terminal_error_window": controller_summary.get("terminal_error_window", np.nan),
        "terminal_error_quantile": controller_summary.get("terminal_error_quantile", np.nan),
        "terminal_min_error_samples": controller_summary.get(
            "terminal_min_error_samples", np.nan
        ),
    }


def run_controller(controller, data, params):
    if controller == "v2":
        return run_forecast_aware_ems_v2(data, params, HORIZON)
    if controller == "v3":
        return run_forecast_aware_ems_v3(data, params, HORIZON)
    v3_1_params = params.copy()
    v3_1_params.update(V3_1_PARAMETERS)
    return run_forecast_aware_ems_v3_1(data, v3_1_params, HORIZON)


def make_pairwise_comparisons(case_summaries):
    pair_specs = [("v2", "v3"), ("v2", "v3_1"), ("v3", "v3_1")]
    rows = []
    for (condition, reserve_pct), by_controller in case_summaries.items():
        for controller_a, controller_b in pair_specs:
            a, b = by_controller[controller_a], by_controller[controller_b]
            eligible = bool(
                a["physical_validation_passed"]
                and b["physical_validation_passed"]
                and a["terminal_soc_met"]
                and b["terminal_soc_met"]
            )
            rows.append({
                "scenario_id": 1,
                "forecast_condition": condition,
                "minimum_soc_pct": reserve_pct,
                "controller_a": controller_a,
                "controller_b": controller_b,
                "controller_a_cost_usd": a["realized_operating_cost"],
                "controller_b_cost_usd": b["realized_operating_cost"],
                "both_physical_validations_passed": bool(
                    a["physical_validation_passed"]
                    and b["physical_validation_passed"]
                ),
                "both_terminal_targets_met": bool(
                    a["terminal_soc_met"] and b["terminal_soc_met"]
                ),
                "cost_comparison_eligible": eligible,
                "controller_b_minus_a_cost_usd": (
                    b["realized_operating_cost"] - a["realized_operating_cost"]
                    if eligible else np.nan
                ),
                "battery_throughput_difference_kwh": (
                    b["battery_throughput_kwh"] - a["battery_throughput_kwh"]
                    if eligible else np.nan
                ),
            })
    return pd.DataFrame(rows)


def write_figures(summary, pairwise):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [
        f"{condition[:1].upper()}-{int(reserve * 100)}"
        for condition in CONDITIONS for reserve in RESERVES
    ]
    x = np.arange(len(cases))
    width = 0.25
    fig, axis = plt.subplots(figsize=(12, 5.5))
    for index, controller in enumerate(CONTROLLERS):
        rows = summary.loc[summary["controller"] == controller].sort_values(
            ["forecast_condition", "minimum_soc_pct"]
        )
        axis.bar(
            x + (index - 1) * width,
            rows["terminal_soc_pct"].to_numpy(dtype=float),
            width,
            label=controller,
        )
    axis.axhline(50.0, color="black", linestyle="--", linewidth=1, label="50% target")
    axis.set_xticks(x, cases)
    axis.set_ylabel("Terminal SOC (%)")
    axis.set_title("Stage 4.21A.1 terminal SOC by controller and case")
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "terminal_soc_comparison.png", dpi=160)
    plt.close(fig)

    eligible = pairwise.loc[pairwise["cost_comparison_eligible"]].copy()
    fig, axis = plt.subplots(figsize=(12, 5.5))
    if eligible.empty:
        axis.text(0.5, 0.5, "No eligible paired cost comparisons",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
    else:
        eligible["case"] = eligible.apply(
            lambda row: (
                f"{row.forecast_condition[:1].upper()}-"
                f"{int(row.minimum_soc_pct)}"
            ),
            axis=1,
        )
        pair_labels = [
            f"{row.case}\n{row.controller_a}→{row.controller_b}"
            for row in eligible.itertuples()
        ]
        axis.bar(
            np.arange(len(eligible)),
            eligible["controller_b_minus_a_cost_usd"].to_numpy(dtype=float),
            color="#4472C4",
        )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(eligible)), pair_labels, rotation=70, ha="right")
        axis.set_ylabel("Controller B minus A cost (USD)")
        axis.set_title("Eligible paired cost differences only")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eligible_cost_differences.png", dpi=160)
    plt.close(fig)


def write_interpretation(summary, validation, pairwise):
    lines = [
        "# Stage 4.21A.1 comparative pilot",
        "",
        "## Experimental record",
        "",
        "- Nine paired cases: scenario 01 × three forecast conditions × three SOC reserve policies.",
        "- Controllers: original forecast-aware rule-based EMS v2, upper-corridor v3, and historical-error-aware v3.1.",
        "- All controllers used the same Stage 4.18 scenario inputs, physical parameters, initial SOC, 12-step forecast horizon, and 0.01 percentage-point terminal tolerance.",
        "- v3.1 calibration: 24-interval historical window, 0.10 residual quantile, minimum 6 historical samples.",
        "- Dataset classification: synthetic experimental profile, not an observed dataset.",
        "",
        "## Validation",
        "",
        f"- Completed dispatches: {len(summary)}/27.",
        f"- Physical validations passed: {int(validation.physical_validation_passed.sum())}/{len(validation)}.",
        f"- Terminal SOC targets met: {int(summary.terminal_soc_met.sum())}/{len(summary)}.",
        f"- Eligible pairwise cost comparisons: {int(pairwise.cost_comparison_eligible.sum())}/{len(pairwise)}.",
        "",
        "## Case results",
        "",
        summary[[
            "forecast_condition", "minimum_soc_pct", "controller",
            "realized_operating_cost", "battery_throughput_kwh",
            "terminal_soc_pct", "terminal_soc_deviation_pp",
            "terminal_soc_met", "physical_validation_passed",
            "terminal_calibration_available_intervals",
        ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        "## Interpretation limits",
        "",
        "- A pair's cost difference is included only when both controllers pass physical validation and meet the terminal SOC target; the other cost values remain descriptive, not like-for-like.",
        "- The v2/v3/v3.1 pilot contains one synthetic scenario. It does not establish statistical significance, generalization, or real-world performance.",
        "- Battery throughput is a cycling proxy, not a direct degradation or lifetime estimate.",
        "- v3.1 calibration availability is reported; its historical-residual mechanism is causal but does not guarantee terminal SOC.",
        "",
    ]
    (OUTPUT_DIR / "pilot_interpretation.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing comparison outputs: {OUTPUT_DIR}"
        )
    OUTPUT_DIR.mkdir(parents=True)

    summaries = []
    validations = []
    case_summaries = {}
    reference_actual = None
    for condition in CONDITIONS:
        input_path = INPUT_DIR / f"{condition}.csv"
        if not input_path.exists():
            raise FileNotFoundError(f"Required Stage 4.18 input not found: {input_path}")
        data = pd.read_csv(input_path)
        if len(data) != 168:
            raise ValueError(f"{input_path}: expected 168 hourly rows, found {len(data)}")
        if "data_status" not in data.columns or not (
            data["data_status"] == "SYNTHETIC_EXPERIMENTAL"
        ).all():
            raise ValueError(f"{input_path}: missing or unexpected synthetic data status")
        actual = data[["hour", "pv_kw", "load_kw", "buy_price", "sell_price"]].to_numpy(float)
        if not np.isfinite(actual).all():
            raise ValueError(f"{input_path}: non-finite actual data")
        if reference_actual is None:
            reference_actual = actual
        elif not np.allclose(reference_actual, actual, atol=1e-9, rtol=0):
            raise ValueError("Actual profiles differ across forecast conditions")

        for reserve in RESERVES:
            params = PARAMS.copy()
            params["minimum_soc"] = reserve
            reserve_pct = int(reserve * 100)
            case_key = (condition, reserve_pct)
            case_summaries[case_key] = {}

            for controller in CONTROLLERS:
                configured_params = params.copy()
                if controller == "v3_1":
                    configured_params.update(V3_1_PARAMETERS)
                config = {
                    key: configured_params[key]
                    for key in CONFIGURATION_KEYS
                }
                if controller == "v3_1":
                    config.update(V3_1_PARAMETERS)

                started = time.perf_counter()
                run_error = ""
                dispatch = None
                controller_summary = {}
                try:
                    dispatch, controller_summary = run_controller(
                        controller, data, configured_params
                    )
                except RuntimeError as exc:
                    run_error = str(exc)
                runtime = time.perf_counter() - started

                if dispatch is None:
                    validation = {
                        "physical_validation_passed": False,
                        "validation_errors": run_error,
                    }
                    metrics = {
                        "realized_operating_cost": np.nan,
                        "grid_import_kwh": np.nan,
                        "grid_export_kwh": np.nan,
                        "battery_charge_kwh": np.nan,
                        "battery_discharge_kwh": np.nan,
                        "battery_throughput_kwh": np.nan,
                        "minimum_soc_pct": np.nan,
                        "maximum_soc_pct": np.nan,
                        "terminal_soc_pct": np.nan,
                        "terminal_soc_target_pct": 100 * params["terminal_soc"],
                        "terminal_soc_error_pp": np.nan,
                        "terminal_soc_deviation_pp": np.nan,
                        "terminal_soc_met": False,
                        "terminal_infeasibility_flag": True,
                        "max_power_balance_residual_kw": np.nan,
                        "max_pv_balance_residual_kw": np.nan,
                        "max_battery_energy_residual_kwh": np.nan,
                        "battery_to_grid_export_kwh": np.nan,
                        "simultaneous_charge_discharge_intervals": np.nan,
                        "terminal_calibration_available_intervals": np.nan,
                        "terminal_calibration_available_rate": np.nan,
                        "terminal_error_quantile_kw_min": np.nan,
                        "terminal_error_quantile_kw_max": np.nan,
                        "terminal_error_window": config.get("terminal_error_window", np.nan),
                        "terminal_error_quantile": config.get("terminal_error_quantile", np.nan),
                        "terminal_min_error_samples": config.get("terminal_min_error_samples", np.nan),
                    }
                else:
                    validation = validate_dispatch(dispatch, data, configured_params)
                    metrics = calculate_metrics(
                        dispatch, data, configured_params, controller_summary
                    )
                    controller_dir = "v3_1" if controller == "v3_1" else controller
                    case_dir = (
                        OUTPUT_DIR / condition / f"minimum_soc_{reserve_pct}"
                        / controller_dir
                    )
                    case_dir.mkdir(parents=True, exist_ok=True)
                    dispatch.to_csv(case_dir / "dispatch.csv", index=False)

                row = {
                    "scenario_id": 1,
                    "scenario_seed": int(data["scenario_seed"].iloc[0]),
                    "dataset": str(input_path.relative_to(ROOT)),
                    "forecast_condition": condition,
                    "minimum_soc_pct": reserve_pct,
                    "controller": controller,
                    "controller_version": controller,
                    "data_status": "SYNTHETIC_EXPERIMENTAL",
                    "prediction_horizon_steps": HORIZON,
                    "terminal_soc_tolerance_pp": TERMINAL_TOLERANCE_PP,
                    "parameter_configuration_json": json.dumps(config, sort_keys=True),
                    "runtime_seconds": runtime,
                    "run_error": run_error,
                    **metrics,
                    "physical_validation_passed": validation["physical_validation_passed"],
                    "validation_errors": validation["validation_errors"],
                }
                summaries.append(row)
                validations.append({
                    "scenario_id": 1,
                    "forecast_condition": condition,
                    "minimum_soc_pct": reserve_pct,
                    "controller": controller,
                    "terminal_soc_met": metrics["terminal_soc_met"],
                    "terminal_soc_pct": metrics["terminal_soc_pct"],
                    "terminal_soc_target_pct": metrics["terminal_soc_target_pct"],
                    **validation,
                })
                case_summaries[case_key][controller] = row

    summary_df = pd.DataFrame(summaries)
    validation_df = pd.DataFrame(validations)
    pairwise_df = make_pairwise_comparisons(case_summaries)

    wide_rows = []
    for (condition, reserve_pct), controllers in case_summaries.items():
        row = {
            "scenario_id": 1,
            "forecast_condition": condition,
            "minimum_soc_pct": reserve_pct,
        }
        for controller in CONTROLLERS:
            result = controllers[controller]
            row[f"{controller}_cost_usd"] = result["realized_operating_cost"]
            row[f"{controller}_terminal_soc_pct"] = result["terminal_soc_pct"]
            row[f"{controller}_terminal_soc_met"] = result["terminal_soc_met"]
            row[f"{controller}_physical_validation_passed"] = result[
                "physical_validation_passed"
            ]
        for left, right in [("v2", "v3"), ("v2", "v3_1"), ("v3", "v3_1")]:
            comparison = pairwise_df.loc[
                (pairwise_df["forecast_condition"] == condition)
                & (pairwise_df["minimum_soc_pct"] == reserve_pct)
                & (pairwise_df["controller_a"] == left)
                & (pairwise_df["controller_b"] == right)
            ].iloc[0]
            row[f"{right}_minus_{left}_cost_usd"] = comparison[
                "controller_b_minus_a_cost_usd"
            ]
            row[f"{left}_vs_{right}_cost_eligible"] = comparison[
                "cost_comparison_eligible"
            ]
        wide_rows.append(row)
    comparison_df = pd.DataFrame(wide_rows)

    summary_df.to_csv(OUTPUT_DIR / "pilot_summary.csv", index=False)
    validation_df.to_csv(OUTPUT_DIR / "pilot_validation.csv", index=False)
    comparison_df.to_csv(
        OUTPUT_DIR / "comparison_v2_v3_v3_1.csv", index=False
    )
    pairwise_df.to_csv(OUTPUT_DIR / "pairwise_comparison.csv", index=False)
    write_figures(summary_df, pairwise_df)
    write_interpretation(summary_df, validation_df, pairwise_df)

    print("\nSTAGE 4.21A.1 COMPARATIVE PILOT")
    print(f"Runs: {len(summary_df)}/27")
    print(
        f"Physical validations passed: "
        f"{int(validation_df.physical_validation_passed.sum())}/{len(validation_df)}"
    )
    print(
        f"Terminal SOC targets met: "
        f"{int(summary_df.terminal_soc_met.sum())}/{len(summary_df)}"
    )
    print(
        f"Eligible pairwise cost comparisons: "
        f"{int(pairwise_df.cost_comparison_eligible.sum())}/{len(pairwise_df)}"
    )
    print(f"Output directory: {OUTPUT_DIR}")
    if not validation_df.physical_validation_passed.all():
        raise RuntimeError(
            "One or more dispatches failed physical validation; "
            "inspect pilot_validation.csv."
        )


if __name__ == "__main__":
    main()
