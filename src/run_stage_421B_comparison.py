"""Run the paired Stage 4.21B comparison of rule-based EMS v2 and v3.1."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ems_optimizer import PARAMS
from compare_stage_421A1_controllers import (
    CONFIGURATION_KEYS,
    DISPATCH_COLUMNS,
    HORIZON,
    PHYSICAL_TOLERANCE,
    TERMINAL_TOLERANCE_PP,
    V3_1_PARAMETERS,
    calculate_metrics,
    run_controller,
    validate_dispatch,
)
from generate_forecast_data_418 import (
    BASE_SEED as STAGE418_BASE_SEED,
    FORECAST_COLUMNS as STAGE418_FORECAST_COLUMNS,
    FORECAST_LEVELS as STAGE418_FORECAST_LEVELS,
    REQUIRED_COLUMNS as STAGE418_ACTUAL_COLUMNS,
    create_common_random_draws,
    generate_forecast_variant,
)


INPUT_DIR = ROOT / "data" / "forecasts" / "stage_418"
OUTPUT_DIR = ROOT / "results" / "stage_421B_v2_v3_1_comparison"
SCENARIO_IDS = tuple(range(1, 21))
CONDITIONS = ("perfect", "moderate", "severe")
RESERVE_POLICIES = (0.20, 0.30, 0.40)
CONTROLLERS = ("v2", "v3_1")
EXPECTED_HOURS = 168
EXPERIMENT_ID = "stage_421B_v2_v3_1_comparison"
DATASET_VERSION = "stage_418_synthetic_forecasts"
PILOT_SCENARIO_ID = 1

ACTUAL_COLUMNS = [
    "hour", "day", "hour_of_day", "pv_kw", "load_kw",
    "buy_price", "sell_price",
]
FORECAST_COLUMNS = [
    "pv_forecast_kw", "load_forecast_kw",
    "buy_price_forecast", "sell_price_forecast",
]
REQUIRED_INPUT_COLUMNS = ACTUAL_COLUMNS + FORECAST_COLUMNS
SEED_COLUMNS = ("scenario_seed", "forecast_seed")
SUMMARY_FILE = "run_summary.csv"
VALIDATION_FILE = "validation_report.csv"
REGISTRY_FILE = "experiment_registry.csv"
MANIFEST_FILE = "run_manifest.json"

LOGGER = logging.getLogger("stage_421B")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Value is not JSON serializable: {type(value).__name__}")


def _atomic_json(data: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_jsonable) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_csv(data: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False)
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_value(data: pd.DataFrame, column: str) -> int | None:
    if column not in data.columns:
        return None
    values = pd.to_numeric(data[column], errors="raise").dropna().unique()
    if len(values) != 1:
        raise ValueError(f"{column} must contain one consistent value per input")
    return int(values[0])


def load_scenario(scenario_id: int) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """Load Stage 4.18 inputs and verify paired actual profiles and forecasts."""
    datasets: dict[str, pd.DataFrame] = {}
    seeds: dict[str, int | None] = {}

    for condition in CONDITIONS:
        input_path = INPUT_DIR / f"scenario_{scenario_id:02d}" / f"{condition}.csv"
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing Stage 4.18 input: {input_path}")

        data = pd.read_csv(input_path)
        missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in data]
        if missing:
            raise ValueError(f"{input_path}: missing columns {missing}")
        if len(data) != EXPECTED_HOURS:
            raise ValueError(
                f"{input_path}: expected {EXPECTED_HOURS} hourly rows, found {len(data)}"
            )

        numeric_columns = list(dict.fromkeys(REQUIRED_INPUT_COLUMNS))
        numeric = data[numeric_columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"{input_path}: non-finite numeric values")
        if not np.array_equal(numeric["hour"].to_numpy(), np.arange(EXPECTED_HOURS)):
            raise ValueError(f"{input_path}: hours must be 0..{EXPECTED_HOURS - 1}")
        if not np.array_equal(numeric["day"].to_numpy(), np.repeat(np.arange(1, 8), 24)):
            raise ValueError(f"{input_path}: expected seven consecutive 24-hour days")

        nonnegative = [
            "pv_kw", "load_kw", "buy_price", "sell_price",
            *FORECAST_COLUMNS,
        ]
        if (numeric[nonnegative] < 0).any().any():
            raise ValueError(f"{input_path}: negative values in physical or forecast data")
        if "scenario_id" not in data or not (data["scenario_id"] == scenario_id).all():
            raise ValueError(f"{input_path}: scenario_id does not match its directory")
        if "forecast_condition" not in data or not (
            data["forecast_condition"] == condition
        ).all():
            raise ValueError(f"{input_path}: forecast_condition does not match its file")
        if "data_status" not in data or not (
            data["data_status"] == "SYNTHETIC_EXPERIMENTAL"
        ).all():
            raise ValueError(f"{input_path}: expected SYNTHETIC_EXPERIMENTAL data")

        for column in REQUIRED_INPUT_COLUMNS:
            data[column] = numeric[column]
        seeds_for_file = {
            column: _seed_value(data, column) for column in SEED_COLUMNS
        }
        data.attrs["input_path"] = str(input_path)
        data.attrs["input_sha256"] = _sha256(input_path)
        data.attrs["source_scenario_seed"] = seeds_for_file["scenario_seed"]
        data.attrs["source_forecast_seed_field"] = seeds_for_file["forecast_seed"]
        datasets[condition] = data

    reference = datasets["perfect"]
    for condition in ("moderate", "severe"):
        candidate = datasets[condition]
        for column in ACTUAL_COLUMNS:
            if not np.array_equal(
                reference[column].to_numpy(),
                candidate[column].to_numpy(),
            ):
                raise ValueError(
                    f"Scenario {scenario_id}: actual {column} differs "
                    f"between perfect and {condition} forecasts"
                )

    for actual_column, forecast_column in zip(ACTUAL_COLUMNS[3:], FORECAST_COLUMNS):
        if not np.array_equal(
            reference[actual_column].to_numpy(),
            reference[forecast_column].to_numpy(),
        ):
            raise ValueError(
                f"Scenario {scenario_id}: perfect forecast {forecast_column} "
                f"does not equal {actual_column}"
            )

    draws = create_common_random_draws(scenario_id, EXPECTED_HOURS)
    actual_data = reference[STAGE418_ACTUAL_COLUMNS].copy()
    maximum_reproduction_error = 0.0
    for condition, settings in STAGE418_FORECAST_LEVELS.items():
        regenerated = generate_forecast_variant(
            actual_data,
            scenario_id,
            condition,
            settings,
            draws,
        )
        saved = datasets[condition]
        regenerated_values = regenerated[STAGE418_FORECAST_COLUMNS].to_numpy(float)
        saved_values = saved[STAGE418_FORECAST_COLUMNS].to_numpy(float)
        maximum_reproduction_error = max(
            maximum_reproduction_error,
            float(np.abs(regenerated_values - saved_values).max()),
        )
        if not np.allclose(regenerated_values, saved_values, atol=1e-12, rtol=0):
            raise ValueError(
                f"Scenario {scenario_id}: {condition} forecasts do not reproduce "
                "from the Stage 4.18 generator and recorded seed rule"
            )

    generation_seed = STAGE418_BASE_SEED + scenario_id * 1009
    for data in datasets.values():
        data.attrs["stage418_forecast_generation_seed"] = generation_seed
        data.attrs["stage418_forecast_reproduction_max_abs_error"] = (
            maximum_reproduction_error
        )

    seeds = {
        "source_scenario_seed": datasets["perfect"].attrs["source_scenario_seed"],
        "source_forecast_seed_field": datasets["perfect"].attrs[
            "source_forecast_seed_field"
        ],
        "stage418_forecast_generation_seed": generation_seed,
    }
    return datasets, seeds


def _controller_parameters(reserve: float, controller: str) -> dict[str, Any]:
    params = PARAMS.copy()
    params["minimum_soc"] = reserve
    if controller == "v3_1":
        params.update(V3_1_PARAMETERS)
    return params


def _parameter_record(params: dict[str, Any]) -> dict[str, Any]:
    record = {key: params[key] for key in CONFIGURATION_KEYS if key in params}
    record.update({key: params[key] for key in V3_1_PARAMETERS if key in params})
    return record


def _run_key(
    scenario_id: int,
    condition: str,
    reserve_pct: int,
    controller: str,
) -> tuple[int, str, int, str]:
    return scenario_id, condition, reserve_pct, controller


def _dispatch_path(
    scenario_id: int,
    condition: str,
    reserve_pct: int,
    controller: str,
) -> Path:
    return (
        OUTPUT_DIR / "dispatch" / controller
        / f"scenario_{scenario_id:02d}"
        / f"{condition}_minimum_soc_{reserve_pct}"
        / "dispatch.csv"
    )


def _metrics(
    dispatch: pd.DataFrame,
    data: pd.DataFrame,
    params: dict[str, Any],
    controller_summary: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    values = calculate_metrics(dispatch, data, params, controller_summary)
    values["minimum_observed_soc_pct"] = values.pop("minimum_soc_pct")
    dt = float(params["time_step_hours"])
    pv_energy = float(data["pv_kw"].sum() * dt)
    load_energy = float(data["load_kw"].sum() * dt)
    pv_to_load = float(dispatch["pv_to_load_kw"].sum() * dt)
    pv_to_battery = float(dispatch["pv_charge_kw"].sum() * dt)
    pv_export = float(dispatch["grid_export_kw"].sum() * dt)
    grid_to_load = float(dispatch["grid_to_load_kw"].sum() * dt)
    curtailed = float(dispatch["curtailment_kw"].sum() * dt)
    soc = np.concatenate([
        dispatch["soc_start_pct"].to_numpy(dtype=float),
        dispatch["soc_end_pct"].to_numpy(dtype=float),
    ])
    net_load_error = (
        data["load_forecast_kw"].to_numpy(dtype=float)
        - data["pv_forecast_kw"].to_numpy(dtype=float)
        - (
            data["load_kw"].to_numpy(dtype=float)
            - data["pv_kw"].to_numpy(dtype=float)
        )
    )
    failed_checks = [
        key for key, passed in validation.items()
        if key not in {"physical_validation_passed", "validation_errors"}
        and passed is False
    ]

    def forecast_error(
        actual_column: str,
        forecast_column: str,
        unit_suffix: str,
    ) -> dict[str, float]:
        error = (
            data[forecast_column].to_numpy(dtype=float)
            - data[actual_column].to_numpy(dtype=float)
        )
        return {
            f"{actual_column}_forecast_mae{unit_suffix}": float(np.mean(np.abs(error))),
            f"{actual_column}_forecast_rmse{unit_suffix}": float(
                np.sqrt(np.mean(error**2))
            ),
            f"{actual_column}_forecast_bias{unit_suffix}": float(np.mean(error)),
        }

    def total_pv_fraction(energy: float) -> float:
        return float(100 * energy / pv_energy) if pv_energy > 0 else np.nan

    metrics = {
        **values,
        "pv_generation_kwh": pv_energy,
        "load_demand_kwh": load_energy,
        "pv_to_load_kwh": pv_to_load,
        "pv_to_battery_kwh": pv_to_battery,
        "pv_export_kwh": pv_export,
        "curtailment_kwh": curtailed,
        "pv_utilization_pct": total_pv_fraction(
            pv_to_load + pv_to_battery + pv_export
        ),
        "pv_self_consumption_pct": total_pv_fraction(pv_to_load + pv_to_battery),
        "pv_curtailment_pct": total_pv_fraction(curtailed),
        "grid_to_load_kwh": grid_to_load,
        "grid_import_per_load_energy_pct": (
            float(100 * values["grid_import_kwh"] / load_energy)
            if load_energy > 0 else np.nan
        ),
        "grid_to_load_share_pct": (
            float(100 * grid_to_load / load_energy) if load_energy > 0 else np.nan
        ),
        "soc_std_pct": float(np.std(soc)),
        "soc_range_pp": float(soc.max() - soc.min()),
        "max_hourly_soc_change_pp": float(
            np.abs(
                dispatch["soc_end_pct"].to_numpy(dtype=float)
                - dispatch["soc_start_pct"].to_numpy(dtype=float)
            ).max()
        ),
        "physical_constraint_violation_count": len(failed_checks),
        "physical_constraint_violations": "; ".join(failed_checks),
        "net_load_forecast_mae_kw": float(np.mean(np.abs(net_load_error))),
        "net_load_forecast_rmse_kw": float(np.sqrt(np.mean(net_load_error**2))),
        "net_load_forecast_bias_kw": float(np.mean(net_load_error)),
        **forecast_error("pv_kw", "pv_forecast_kw", "_kw"),
        **forecast_error("load_kw", "load_forecast_kw", "_kw"),
        **forecast_error("buy_price", "buy_price_forecast", ""),
        **forecast_error("sell_price", "sell_price_forecast", ""),
    }
    return metrics


def _registry_record(
    scenario_id: int,
    condition: str,
    reserve: float,
    controller: str,
    params: dict[str, Any],
    data: pd.DataFrame,
    run_status: str,
    runtime_seconds: float,
    dispatch_path: Path | None,
    error: str = "",
) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "run_id": (
            f"s{scenario_id:02d}_{condition}_soc{int(reserve * 100)}_{controller}"
        ),
        "controller": controller,
        "controller_version": controller,
        "dataset_version": DATASET_VERSION,
        "dataset_file": data.attrs["input_path"],
        "scenario_id": scenario_id,
        "forecast_condition": condition,
        "minimum_soc_pct": int(reserve * 100),
        "experiment_seed": None,
        "source_scenario_seed": data.attrs.get("source_scenario_seed"),
        "source_forecast_seed_field": data.attrs.get("source_forecast_seed_field"),
        "stage418_forecast_generation_seed": data.attrs.get(
            "stage418_forecast_generation_seed"
        ),
        "parameter_configuration_json": json.dumps(
            _parameter_record(params), sort_keys=True
        ),
        "software_python": platform.python_version(),
        "software_numpy": np.__version__,
        "software_pandas": pd.__version__,
        "runtime_seconds": runtime_seconds,
        "run_status": run_status,
        "run_error": error,
        "output_dispatch": (
            str(dispatch_path.relative_to(ROOT)) if dispatch_path else ""
        ),
    }


def _paired_case_row(
    scenario_id: int,
    condition: str,
    reserve_pct: int,
    v2: pd.Series,
    v31: pd.Series,
) -> dict[str, Any]:
    both_physical = bool(
        v2["physical_validation_passed"]
        and v31["physical_validation_passed"]
    )
    both_terminal = bool(v2["terminal_soc_met"] and v31["terminal_soc_met"])
    row = {
        "scenario_id": scenario_id,
        "forecast_condition": condition,
        "minimum_soc_pct": reserve_pct,
        "controller_a": "v2",
        "controller_b": "v3_1",
        "both_physical_validations_passed": both_physical,
        "both_terminal_targets_met": both_terminal,
        "cost_comparison_eligible": both_physical and both_terminal,
        "v2_operating_cost_usd": v2["realized_operating_cost"],
        "v3_1_operating_cost_usd": v31["realized_operating_cost"],
        "raw_cost_delta_v3_1_minus_v2_usd": (
            v31["realized_operating_cost"] - v2["realized_operating_cost"]
        ),
        "eligible_cost_delta_v3_1_minus_v2_usd": (
            v31["realized_operating_cost"] - v2["realized_operating_cost"]
            if both_physical and both_terminal else np.nan
        ),
        "terminal_success_delta_v3_1_minus_v2": (
            int(bool(v31["terminal_soc_met"])) - int(bool(v2["terminal_soc_met"]))
        ),
    }
    for metric in [
        "grid_import_kwh", "grid_export_kwh", "battery_throughput_kwh",
        "terminal_soc_deviation_pp", "pv_utilization_pct",
        "grid_to_load_share_pct",
    ]:
        row[f"delta_{metric}_v3_1_minus_v2"] = (
            float(v31[metric] - v2[metric]) if both_physical else np.nan
        )
    return row


def _pairwise_comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    indexed = summary.set_index(
        ["scenario_id", "forecast_condition", "minimum_soc_pct", "controller"]
    )
    for scenario_id in SCENARIO_IDS:
        for condition in CONDITIONS:
            for reserve in RESERVE_POLICIES:
                reserve_pct = int(reserve * 100)
                v2 = indexed.loc[(scenario_id, condition, reserve_pct, "v2")]
                v31 = indexed.loc[(scenario_id, condition, reserve_pct, "v3_1")]
                rows.append(
                    _paired_case_row(
                        scenario_id, condition, reserve_pct, v2, v31
                    )
                )
    return pd.DataFrame(rows)


def _descriptive_stats(values: pd.Series, prefix: str) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return {
        f"{prefix}_n": int(len(numeric)),
        f"{prefix}_mean": float(numeric.mean()) if len(numeric) else np.nan,
        f"{prefix}_median": float(numeric.median()) if len(numeric) else np.nan,
        f"{prefix}_std": float(numeric.std(ddof=1)) if len(numeric) > 1 else np.nan,
        f"{prefix}_q05": float(numeric.quantile(0.05)) if len(numeric) else np.nan,
        f"{prefix}_q95": float(numeric.quantile(0.95)) if len(numeric) else np.nan,
    }


def _factor_summaries(summary: pd.DataFrame, pairwise: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    outcome_metrics = [
        "realized_operating_cost", "grid_import_kwh", "grid_export_kwh",
        "pv_utilization_pct", "pv_self_consumption_pct", "pv_curtailment_pct",
        "grid_to_load_share_pct", "battery_throughput_kwh",
        "terminal_soc_deviation_pp", "minimum_observed_soc_pct",
        "maximum_soc_pct", "soc_std_pct", "soc_range_pp",
        "runtime_seconds",
    ]
    aggregate_rows = []
    scopes = {
        "all_20_scenarios": summary,
        "excluding_pilot_scenario_01": summary.loc[
            summary["scenario_id"] != PILOT_SCENARIO_ID
        ],
    }
    for scope, scoped in scopes.items():
        for keys, group in scoped.groupby(
            ["controller", "forecast_condition", "minimum_soc_pct"],
            sort=True,
        ):
            row = {
                "scenario_scope": scope,
                "controller": keys[0],
                "forecast_condition": keys[1],
                "minimum_soc_pct": keys[2],
                "scenario_count": int(group["scenario_id"].nunique()),
                "physical_validation_pass_rate": float(
                    group["physical_validation_passed"].mean()
                ),
                "terminal_soc_success_rate": float(group["terminal_soc_met"].mean()),
            }
            for metric in outcome_metrics:
                row.update(_descriptive_stats(group[metric], metric))
            aggregate_rows.append(row)

    paired_rows = []
    for scope, scoped in {
        "all_20_scenarios": pairwise,
        "excluding_pilot_scenario_01": pairwise.loc[
            pairwise["scenario_id"] != PILOT_SCENARIO_ID
        ],
    }.items():
        for keys, group in scoped.groupby(
            ["forecast_condition", "minimum_soc_pct"], sort=True
        ):
            eligible = group.loc[group["cost_comparison_eligible"]]
            row = {
                "scenario_scope": scope,
                "forecast_condition": keys[0],
                "minimum_soc_pct": keys[1],
                "scenario_count": int(group["scenario_id"].nunique()),
                "cost_eligible_pairs": int(len(eligible)),
                "cost_eligible_rate": float(
                    group["cost_comparison_eligible"].mean()
                ),
                **_descriptive_stats(
                    group["raw_cost_delta_v3_1_minus_v2_usd"],
                    "raw_cost_delta",
                ),
                **_descriptive_stats(
                    eligible["eligible_cost_delta_v3_1_minus_v2_usd"],
                    "eligible_cost_delta",
                ),
            }
            for metric in [
                "delta_grid_import_kwh_v3_1_minus_v2",
                "delta_battery_throughput_kwh_v3_1_minus_v2",
                "delta_terminal_soc_deviation_pp_v3_1_minus_v2",
                "delta_pv_utilization_pct_v3_1_minus_v2",
            ]:
                row.update(_descriptive_stats(group[metric], metric))
            paired_rows.append(row)

    return pd.DataFrame(aggregate_rows), pd.DataFrame(paired_rows)


def _scenario_robustness(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario_id, controller), group in summary.groupby(
        ["scenario_id", "controller"], sort=True
    ):
        rows.append({
            "scenario_id": scenario_id,
            "controller": controller,
            "scenario_role": (
                "pilot_and_controller_selection"
                if scenario_id == PILOT_SCENARIO_ID else "controlled_synthetic_variation"
            ),
            "case_count": int(len(group)),
            "physical_valid_cases": int(group["physical_validation_passed"].sum()),
            "terminal_targets_met": int(group["terminal_soc_met"].sum()),
            "terminal_soc_success_rate": float(group["terminal_soc_met"].mean()),
            "mean_terminal_deviation_pp": float(
                group["terminal_soc_deviation_pp"].mean()
            ),
            "max_terminal_deviation_pp": float(
                group["terminal_soc_deviation_pp"].max()
            ),
            "mean_grid_import_kwh": float(group["grid_import_kwh"].mean()),
            "mean_battery_throughput_kwh": float(
                group["battery_throughput_kwh"].mean()
            ),
            "mean_runtime_seconds": float(group["runtime_seconds"].mean()),
        })
    return pd.DataFrame(rows)


def _forecast_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    indexed = summary.set_index(
        ["scenario_id", "controller", "minimum_soc_pct", "forecast_condition"]
    )
    rows = []
    for scenario_id in SCENARIO_IDS:
        for controller in CONTROLLERS:
            for reserve in RESERVE_POLICIES:
                reserve_pct = int(reserve * 100)
                perfect = indexed.loc[
                    (scenario_id, controller, reserve_pct, "perfect")
                ]
                for condition in ("moderate", "severe"):
                    candidate = indexed.loc[
                        (scenario_id, controller, reserve_pct, condition)
                    ]
                    physical = bool(
                        perfect["physical_validation_passed"]
                        and candidate["physical_validation_passed"]
                    )
                    cost_eligible = bool(
                        physical and perfect["terminal_soc_met"]
                        and candidate["terminal_soc_met"]
                    )
                    rows.append({
                        "scenario_id": scenario_id,
                        "scenario_role": (
                            "pilot_and_controller_selection"
                            if scenario_id == PILOT_SCENARIO_ID
                            else "controlled_synthetic_variation"
                        ),
                        "controller": controller,
                        "minimum_soc_pct": reserve_pct,
                        "forecast_condition": condition,
                        "physical_comparison_eligible": physical,
                        "cost_comparison_eligible": cost_eligible,
                        "delta_cost_usd": (
                            candidate["realized_operating_cost"]
                            - perfect["realized_operating_cost"]
                            if cost_eligible else np.nan
                        ),
                        "raw_delta_cost_usd": (
                            candidate["realized_operating_cost"]
                            - perfect["realized_operating_cost"]
                        ),
                        "delta_grid_import_kwh": (
                            candidate["grid_import_kwh"] - perfect["grid_import_kwh"]
                            if physical else np.nan
                        ),
                        "delta_battery_throughput_kwh": (
                            candidate["battery_throughput_kwh"]
                            - perfect["battery_throughput_kwh"]
                            if physical else np.nan
                        ),
                        "delta_terminal_soc_deviation_pp": (
                            candidate["terminal_soc_deviation_pp"]
                            - perfect["terminal_soc_deviation_pp"]
                            if physical else np.nan
                        ),
                        "net_load_forecast_mae_kw": candidate[
                            "net_load_forecast_mae_kw"
                        ],
                    })
    return pd.DataFrame(rows)


def _input_manifest() -> list[dict[str, Any]]:
    items = []
    for scenario_id in SCENARIO_IDS:
        for condition in CONDITIONS:
            path = INPUT_DIR / f"scenario_{scenario_id:02d}" / f"{condition}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing Stage 4.18 input: {path}")
            items.append({
                "path": str(path.relative_to(ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            })
    return items


def _manifest() -> dict[str, Any]:
    inputs = _input_manifest()
    source_files = [
        ROOT / "src" / "forecast_aware_rule_based_ems_v2.py",
        ROOT / "src" / "forecast_aware_rule_based_ems_v3_1.py",
        ROOT / "src" / "compare_stage_421A1_controllers.py",
        ROOT / "src" / "generate_forecast_data_418.py",
        Path(__file__),
    ]
    source_hashes = {
        str(path.relative_to(ROOT)): _sha256(path) for path in source_files
    }
    base = {
        "experiment_id": EXPERIMENT_ID,
        "dataset_version": DATASET_VERSION,
        "dataset_classification": "synthetic controlled variations of a base profile",
        "scenario_ids": list(SCENARIO_IDS),
        "forecast_conditions": list(CONDITIONS),
        "minimum_soc_policies": [int(value * 100) for value in RESERVE_POLICIES],
        "controllers": list(CONTROLLERS),
        "expected_runs": (
            len(SCENARIO_IDS) * len(CONDITIONS)
            * len(RESERVE_POLICIES) * len(CONTROLLERS)
        ),
        "prediction_horizon_steps": HORIZON,
        "terminal_soc_tolerance_pp": TERMINAL_TOLERANCE_PP,
        "physical_tolerance": PHYSICAL_TOLERANCE,
        "v3_1_parameters": V3_1_PARAMETERS,
        "parameter_base": PARAMS,
        "controller_random_seed": None,
        "input_manifest": inputs,
        "source_sha256": source_hashes,
        "forecast_generation": {
            "script": "src/generate_forecast_data_418.py",
            "base_seed": STAGE418_BASE_SEED,
            "scenario_seed_rule": "base_seed + scenario_id * 1009",
            "regenerated_forecasts_verified": True,
            "common_random_draws_shared_by_imperfect_conditions": True,
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "pilot_scenario_id": PILOT_SCENARIO_ID,
        "statistical_inference": (
            "Descriptive scenario summaries only; scenarios are synthetic variations, "
            "not independent observed datasets."
        ),
    }
    canonical = json.dumps(base, sort_keys=True, separators=(",", ":"), default=_jsonable)
    base["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return base


def _save_tables(
    summary_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    registry_rows: list[dict[str, Any]],
) -> None:
    _atomic_csv(pd.DataFrame(summary_rows), OUTPUT_DIR / SUMMARY_FILE)
    _atomic_csv(pd.DataFrame(validation_rows), OUTPUT_DIR / VALIDATION_FILE)
    _atomic_csv(pd.DataFrame(registry_rows), OUTPUT_DIR / REGISTRY_FILE)


def _write_figures(
    summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        f"{condition[:1].upper()}-{reserve}"
        for condition in CONDITIONS for reserve in (20, 30, 40)
    ]
    positions = np.arange(len(cases))
    fig, axis = plt.subplots(figsize=(12, 5.5))
    for controller in CONTROLLERS:
        values = []
        for condition in CONDITIONS:
            for reserve in (20, 30, 40):
                group = summary.loc[
                    (summary["controller"] == controller)
                    & (summary["forecast_condition"] == condition)
                    & (summary["minimum_soc_pct"] == reserve)
                ]
                values.append(100 * float(group["terminal_soc_met"].mean()))
        axis.plot(positions, values, marker="o", label=controller)
    axis.set_xticks(positions, cases)
    axis.set_ylim(-3, 103)
    axis.set_ylabel("Terminal target success (%)")
    axis.set_title("Stage 4.21B terminal SOC success by factor cell (n=20)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "terminal_soc_success.png", dpi=160)
    plt.close(fig)

    scoped = paired_summary.loc[
        paired_summary["scenario_scope"] == "all_20_scenarios"
    ].copy()
    labels = [
        f"{condition[:1].upper()}-{reserve}"
        for condition in CONDITIONS for reserve in (20, 30, 40)
    ]
    means = []
    counts = []
    for condition in CONDITIONS:
        for reserve in (20, 30, 40):
            row = scoped.loc[
                (scoped["forecast_condition"] == condition)
                & (scoped["minimum_soc_pct"] == reserve)
            ]
            means.append(float(row["eligible_cost_delta_mean"].iloc[0]))
            counts.append(int(row["cost_eligible_pairs"].iloc[0]))
    fig, axis = plt.subplots(figsize=(10, 5.5))
    bars = axis.bar(np.arange(len(labels)), means, color="#4472C4")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.set_ylabel("Eligible mean cost delta (v3.1 − v2, USD)")
    axis.set_title("Paired operating-cost differences; labels show eligible n")
    for bar, count in zip(bars, counts):
        axis.annotate(
            f"n={count}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4 if bar.get_height() >= 0 else -12),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(figure_dir / "eligible_paired_cost_delta.png", dpi=160)
    plt.close(fig)


def _write_report(
    summary: pd.DataFrame,
    validation: pd.DataFrame,
    pairwise: pd.DataFrame,
    aggregate: pd.DataFrame,
    paired_aggregate: pd.DataFrame,
    scenario_summary: pd.DataFrame,
    forecast_errors: pd.DataFrame,
    output_dir: Path,
) -> None:
    physical_passed = int(validation["physical_validation_passed"].sum())
    target_successes = (
        summary.groupby("controller")["terminal_soc_met"].sum().to_dict()
    )
    eligible_pairs = int(pairwise["cost_comparison_eligible"].sum())
    overall_cost = paired_aggregate.loc[
        (paired_aggregate["scenario_scope"] == "all_20_scenarios")
    ].copy()
    overall_cost = overall_cost[
        [
            "forecast_condition", "minimum_soc_pct", "cost_eligible_pairs",
            "eligible_cost_delta_mean", "eligible_cost_delta_median",
            "eligible_cost_delta_std",
        ]
    ]
    factor = aggregate.loc[
        (aggregate["scenario_scope"] == "all_20_scenarios")
    ].copy()
    factor_table = factor[
        [
            "controller", "forecast_condition", "minimum_soc_pct",
            "scenario_count", "physical_validation_pass_rate",
            "terminal_soc_success_rate",
            "realized_operating_cost_mean", "grid_import_kwh_mean",
            "grid_to_load_share_pct_mean", "pv_utilization_pct_mean",
            "pv_self_consumption_pct_mean", "pv_curtailment_pct_mean",
            "battery_throughput_kwh_mean",
            "minimum_observed_soc_pct_mean", "maximum_soc_pct_mean",
            "soc_std_pct_mean", "soc_range_pp_mean",
            "terminal_soc_deviation_pp_mean", "runtime_seconds_mean",
        ]
    ]
    pilot = scenario_summary.loc[
        scenario_summary["scenario_id"] == PILOT_SCENARIO_ID
    ][["scenario_id", "controller", "terminal_targets_met", "case_count"]]
    without_pilot = scenario_summary.loc[
        scenario_summary["scenario_id"] != PILOT_SCENARIO_ID
    ].groupby("controller").agg(
        terminal_targets_met=("terminal_targets_met", "sum"),
        case_count=("case_count", "sum"),
    )
    forecast_means = forecast_errors.groupby("forecast_condition").agg(
        net_load_forecast_mae_kw=("net_load_forecast_mae_kw", "mean"),
        pv_kw_forecast_mae_kw=("pv_kw_forecast_mae_kw", "mean"),
        load_kw_forecast_mae_kw=("load_kw_forecast_mae_kw", "mean"),
        buy_price_forecast_mae=("buy_price_forecast_mae", "mean"),
        sell_price_forecast_mae=("sell_price_forecast_mae", "mean"),
    )
    eligible = pairwise.loc[pairwise["cost_comparison_eligible"]]
    cost_deltas = eligible["eligible_cost_delta_v3_1_minus_v2_usd"]
    mean_runtime = summary.groupby("controller")["runtime_seconds"].mean()
    mean_throughput = summary.groupby("controller")["battery_throughput_kwh"].mean()

    report = [
        "# Stage 4.21B: paired v2 vs v3.1 comparison",
        "",
        "## Experimental record",
        "",
        f"- Completed dispatches: {len(summary)}/360.",
        f"- Physical validations passed: {physical_passed}/{len(validation)}.",
        f"- Terminal target successes: v2 {int(target_successes.get('v2', 0))}/180; "
        f"v3.1 {int(target_successes.get('v3_1', 0))}/180.",
        f"- Cost-eligible paired comparisons: {eligible_pairs}/180.",
        "- Design: 20 Stage 4.18 scenarios × three forecast conditions × three minimum-SOC policies × two controllers.",
        "- Both controllers received the same actual data, forecasts, tariffs, system parameters, initial SOC, and terminal target within each paired case.",
        "- v3.1 used the pilot-fixed historical residual configuration: window 24, quantile 0.10, minimum 6 samples. Residuals use only information available through the current decision interval.",
        "- Controller dispatch is deterministic. The Stage 4.18 generator seed (`41800 + scenario_id × 1009`) is recorded and verified by reproducing all 60 forecast files from the existing generator; inherited seed columns are labeled separately in the registry.",
        "- Calibration was available for 13 of 168 intervals per v3.1 run (7.74%); it was used only when the terminal was within its configured horizon.",
        "- Metric definitions: PV utilization counts PV delivered to load, charged into the battery, or exported; PV self-consumption excludes exports. Grid-to-load share is direct grid supply divided by load demand. Total grid imports also include any grid charging.",
        "",
        "## Descriptive paired outcomes",
        "",
        overall_cost.to_string(index=False, float_format=lambda value: f"{value:.5f}"),
        "",
        "Eligible cost deltas include a case only when both controllers passed physical validation and met the same 50% terminal SOC target within 0.01 percentage points. Raw cost outcomes for other pairs remain available in `run_summary.csv`, but are not treated as like-for-like.",
        "",
        "## Controller outcome",
        "",
        f"- v3.1 met the terminal target in {int(target_successes.get('v3_1', 0))}/180 cases; v2 met it in {int(target_successes.get('v2', 0))}/180. There were {int((pairwise['terminal_success_delta_v3_1_minus_v2'] > 0).sum())} cases improved by v3.1 and {int((pairwise['terminal_success_delta_v3_1_minus_v2'] < 0).sum())} cases regressed.",
        f"- Among {eligible_pairs} eligible cost pairs, v3.1 was cheaper in {int((cost_deltas < -1e-9).sum())}, equal within numerical tolerance in {int((cost_deltas.abs() <= 1e-9).sum())}, and more expensive in {int((cost_deltas > 1e-9).sum())}. Mean eligible delta was ${cost_deltas.mean():.5f} per seven-day case.",
        f"- Mean throughput was {mean_throughput['v2']:.4f} kWh/run for v2 and {mean_throughput['v3_1']:.4f} kWh/run for v3.1. Mean runtime was {mean_runtime['v2']:.4f} and {mean_runtime['v3_1']:.4f} seconds/run, respectively.",
        "",
        "## Factor-cell summaries",
        "",
        factor_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "",
        "## Forecast error",
        "",
        forecast_means.to_string(float_format=lambda value: f"{value:.5f}"),
        "",
        "## Pilot-scenario sensitivity",
        "",
        f"Scenario 01 was the Stage 4.21A.1 controller-selection pilot. Its outcome is reported in `scenario_robustness.csv`; factor summaries also provide an `excluding_pilot_scenario_01` scope. The 19 remaining scenarios are still controlled synthetic variations, not an independent observed test set.",
        "",
        pilot.to_string(index=False),
        "",
        without_pilot.to_string(),
        "",
        "## Interpretation limits",
        "",
        "- Scenarios 1–20 are controlled synthetic variations of a base profile. They are not 20 independent observed datasets; summaries and quantiles are descriptive, with no significance claim.",
        "- The experiment covers one synthetic seven-day profile family and the repository's configured battery/grid assumptions. It does not establish real-world performance or external validity.",
        "- The pilot scenario informed controller selection and is therefore also shown separately from the other 19 scenarios.",
        "- Battery throughput is a cycling proxy, not a direct battery degradation or lifetime estimate.",
        "- Cost comparisons across different reserve policies are not pooled; each factor cell has the same reserve policy and terminal target for its controller pair.",
        "- A controller may meet a terminal target while failing other objectives; review physical validation and all metrics alongside cost.",
        "",
    ]
    (output_dir / "stage_421B_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


def _load_existing(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def _write_analysis(summary: pd.DataFrame, validation: pd.DataFrame) -> None:
    pairwise = _pairwise_comparisons(summary)
    aggregate, paired_aggregate = _factor_summaries(summary, pairwise)
    scenario_summary = _scenario_robustness(summary)
    sensitivity = _forecast_sensitivity(summary)
    forecast_errors = summary[
        [
            "scenario_id", "forecast_condition", "controller",
            "minimum_soc_pct", "pv_kw_forecast_mae_kw",
            "load_kw_forecast_mae_kw", "buy_price_forecast_mae",
            "sell_price_forecast_mae", "net_load_forecast_mae_kw",
        ]
    ].copy()
    _atomic_csv(pairwise, OUTPUT_DIR / "paired_comparison.csv")
    _atomic_csv(aggregate, OUTPUT_DIR / "factor_cell_summary.csv")
    _atomic_csv(paired_aggregate, OUTPUT_DIR / "paired_factor_summary.csv")
    _atomic_csv(scenario_summary, OUTPUT_DIR / "scenario_robustness.csv")
    _atomic_csv(sensitivity, OUTPUT_DIR / "forecast_sensitivity.csv")
    _atomic_csv(forecast_errors, OUTPUT_DIR / "forecast_error_metrics.csv")
    _write_figures(summary, paired_aggregate, OUTPUT_DIR)
    _write_report(
        summary, validation, pairwise, aggregate, paired_aggregate,
        scenario_summary, summary, OUTPUT_DIR,
    )


def _key_from_record(row: pd.Series | dict[str, Any]) -> tuple[int, str, int, str]:
    return (
        int(row["scenario_id"]),
        str(row["forecast_condition"]),
        int(float(row["minimum_soc_pct"])),
        str(row["controller"]),
    )


def _validate_saved_run(
    dispatch_path: Path,
    data: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any]:
    dispatch = pd.read_csv(dispatch_path)
    return validate_dispatch(dispatch, data, params)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partial run only when its saved manifest matches current inputs/code.",
    )
    parser.add_argument(
        "--validate-inputs-only",
        action="store_true",
        help="Validate all 60 Stage 4.18 input files without running controllers.",
    )
    parser.add_argument(
        "--regenerate-analysis",
        action="store_true",
        help=(
            "Rebuild reports and summaries from a completed result folder without "
            "rerunning controller dispatches."
        ),
    )
    return parser.parse_args()


def _regenerate_completed_analysis() -> None:
    if not OUTPUT_DIR.is_dir():
        raise FileNotFoundError(f"Completed result folder not found: {OUTPUT_DIR}")
    manifest_path = OUTPUT_DIR / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing experiment manifest: {manifest_path}")
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if saved_manifest.get("input_manifest") != _input_manifest():
        raise ValueError(
            "Stage 4.18 input files differ from the original run manifest; "
            "refusing to regenerate results against changed data."
        )
    summary = _load_existing(OUTPUT_DIR / SUMMARY_FILE)
    validation = _load_existing(OUTPUT_DIR / VALIDATION_FILE)
    expected_runs = (
        len(SCENARIO_IDS) * len(CONDITIONS)
        * len(RESERVE_POLICIES) * len(CONTROLLERS)
    )
    if len(summary) != expected_runs or len(validation) != expected_runs:
        raise ValueError(
            "Analysis regeneration requires complete summary and validation files."
        )

    loaded = {
        scenario_id: load_scenario(scenario_id)[0] for scenario_id in SCENARIO_IDS
    }
    summary.drop(
        columns=["scenario_seed", "forecast_seed"],
        errors="ignore",
        inplace=True,
    )
    for column in ("validation_errors", "physical_constraint_violations"):
        if column in summary:
            summary[column] = summary[column].astype(object)
    validation_rows = []
    max_forecast_reproduction_error = 0.0
    for index, row in summary.iterrows():
        scenario_id = int(row["scenario_id"])
        condition = str(row["forecast_condition"])
        controller = str(row["controller"])
        data = loaded[scenario_id][condition]
        dispatch_path = ROOT / str(row["output_dispatch"])
        if not dispatch_path.is_file():
            raise FileNotFoundError(f"Missing completed dispatch: {dispatch_path}")

        dispatch = pd.read_csv(dispatch_path)
        if "minimum_soc_policy_pct" not in dispatch:
            raise ValueError(f"{dispatch_path}: missing recorded reserve policy")
        reserve_pct = int(float(dispatch["minimum_soc_policy_pct"].iloc[0]))
        params = _controller_parameters(reserve_pct / 100.0, controller)
        validation_result = validate_dispatch(dispatch, data, params)
        controller_summary = V3_1_PARAMETERS if controller == "v3_1" else {}
        metrics = _metrics(
            dispatch, data, params, controller_summary, validation_result
        )

        for metric, value in metrics.items():
            if metric not in summary:
                summary[metric] = pd.Series([None] * len(summary), dtype=object)
            summary.at[index, metric] = value
        summary.loc[index, "minimum_soc_pct"] = reserve_pct
        summary.loc[index, "source_scenario_seed"] = data.attrs[
            "source_scenario_seed"
        ]
        summary.loc[index, "source_forecast_seed_field"] = data.attrs[
            "source_forecast_seed_field"
        ]
        summary.loc[index, "stage418_forecast_generation_seed"] = data.attrs[
            "stage418_forecast_generation_seed"
        ]
        summary.loc[index, "physical_validation_passed"] = validation_result[
            "physical_validation_passed"
        ]
        summary.loc[index, "validation_errors"] = validation_result[
            "validation_errors"
        ]

        validation_rows.append({
            "scenario_id": scenario_id,
            "source_scenario_seed": data.attrs["source_scenario_seed"],
            "source_forecast_seed_field": data.attrs["source_forecast_seed_field"],
            "stage418_forecast_generation_seed": data.attrs[
                "stage418_forecast_generation_seed"
            ],
            "forecast_condition": condition,
            "minimum_soc_pct": reserve_pct,
            "controller": controller,
            "terminal_soc_met": metrics["terminal_soc_met"],
            "terminal_soc_pct": metrics["terminal_soc_pct"],
            "terminal_soc_target_pct": metrics["terminal_soc_target_pct"],
            **validation_result,
        })
        max_forecast_reproduction_error = max(
            max_forecast_reproduction_error,
            float(data.attrs["stage418_forecast_reproduction_max_abs_error"]),
        )

    registry = _load_existing(OUTPUT_DIR / REGISTRY_FILE)
    registry_rows = []
    for _, row in registry.iterrows():
        scenario_id = int(row["scenario_id"])
        condition = str(row["forecast_condition"])
        controller = str(row["controller"])
        data = loaded[scenario_id][condition]
        reserve_pct = int(float(row["minimum_soc_pct"]))
        params = _controller_parameters(reserve_pct / 100.0, controller)
        dispatch_path = ROOT / str(row["output_dispatch"])
        registry_rows.append(_registry_record(
            scenario_id,
            condition,
            reserve_pct / 100.0,
            controller,
            params,
            data,
            str(row["run_status"]),
            float(row["runtime_seconds"]),
            dispatch_path,
            str(row.get("run_error", "")),
        ))
    registry = pd.DataFrame(registry_rows)
    validation = pd.DataFrame(validation_rows)

    _atomic_csv(summary, OUTPUT_DIR / SUMMARY_FILE)
    _atomic_csv(validation, OUTPUT_DIR / VALIDATION_FILE)
    _atomic_csv(registry, OUTPUT_DIR / REGISTRY_FILE)
    _write_analysis(summary, validation)
    _atomic_json({
        "experiment_id": EXPERIMENT_ID,
        "original_run_manifest_sha256": saved_manifest.get("manifest_sha256"),
        "analysis_source_sha256": _sha256(Path(__file__)),
        "forecast_generator_source_sha256": _sha256(
            ROOT / "src" / "generate_forecast_data_418.py"
        ),
        "input_manifest_sha256_verified": True,
        "forecast_files_reproduced": len(SCENARIO_IDS) * len(CONDITIONS),
        "forecast_generation_seed_rule": (
            f"{STAGE418_BASE_SEED} + scenario_id * 1009"
        ),
        "maximum_forecast_reproduction_absolute_error": (
            max_forecast_reproduction_error
        ),
        "seed_field_labels_corrected": True,
    }, OUTPUT_DIR / "analysis_regeneration.json")
    print("Regenerated Stage 4.21B analysis and seed provenance from saved outputs.")


def main() -> None:
    args = _parse_args()
    if args.regenerate_analysis:
        _regenerate_completed_analysis()
        return
    loaded: dict[int, tuple[dict[str, pd.DataFrame], dict[str, int | None]]] = {}
    for scenario_id in SCENARIO_IDS:
        loaded[scenario_id] = load_scenario(scenario_id)

    if args.validate_inputs_only:
        print(
            f"Validated {len(SCENARIO_IDS) * len(CONDITIONS)} Stage 4.18 input files; "
            "actual profiles are paired and perfect forecasts equal actuals."
        )
        return

    manifest = _manifest()
    if OUTPUT_DIR.exists():
        if not args.resume:
            raise FileExistsError(
                f"Refusing to overwrite existing experiment output: {OUTPUT_DIR}. "
                "Use --resume only for a matching partial run."
            )
        manifest_path = OUTPUT_DIR / MANIFEST_FILE
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without the original {MANIFEST_FILE}: {manifest_path}"
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != manifest:
            raise ValueError(
                "Saved experiment manifest differs from current inputs, configuration, "
                "or source files; refusing resume."
            )
    else:
        if args.resume:
            raise FileNotFoundError(f"Cannot resume; no output directory exists: {OUTPUT_DIR}")
        OUTPUT_DIR.mkdir(parents=True)
        _atomic_json(manifest, OUTPUT_DIR / MANIFEST_FILE)

    log_path = OUTPUT_DIR / "experiment.log"
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(handler)

    summary_rows = _load_existing(OUTPUT_DIR / SUMMARY_FILE).to_dict("records")
    validation_rows = _load_existing(OUTPUT_DIR / VALIDATION_FILE).to_dict("records")
    registry_rows = _load_existing(OUTPUT_DIR / REGISTRY_FILE).to_dict("records")
    summary_by_key = {_key_from_record(row): row for row in summary_rows}
    validation_by_key = {_key_from_record(row): row for row in validation_rows}
    registry_by_key = {_key_from_record(row): row for row in registry_rows}

    expected_runs = (
        len(SCENARIO_IDS) * len(CONDITIONS)
        * len(RESERVE_POLICIES) * len(CONTROLLERS)
    )
    attempted = 0
    started_all = time.perf_counter()
    LOGGER.info("Starting %s; expected runs=%d", EXPERIMENT_ID, expected_runs)

    for scenario_id in SCENARIO_IDS:
        datasets, seeds = loaded[scenario_id]
        for condition in CONDITIONS:
            data = datasets[condition]
            for reserve in RESERVE_POLICIES:
                reserve_pct = int(reserve * 100)
                for controller in CONTROLLERS:
                    key = _run_key(scenario_id, condition, reserve_pct, controller)
                    params = _controller_parameters(reserve, controller)
                    dispatch_path = _dispatch_path(
                        scenario_id, condition, reserve_pct, controller
                    )

                    existing = summary_by_key.get(key)
                    if existing and existing.get("run_status") == "completed":
                        if not dispatch_path.is_file():
                            raise FileNotFoundError(
                                f"Completed registry row has no dispatch: {dispatch_path}"
                            )
                        saved_validation = _validate_saved_run(dispatch_path, data, params)
                        if bool(saved_validation["physical_validation_passed"]) != bool(
                            existing["physical_validation_passed"]
                        ):
                            raise ValueError(
                                f"Saved dispatch validation changed for {dispatch_path}"
                            )
                        attempted += 1
                        continue

                    if dispatch_path.exists():
                        raise FileExistsError(
                            f"Dispatch exists without a completed registry row: {dispatch_path}. "
                            "Inspect it before removing or recovering it."
                        )

                    attempted += 1
                    run_started = time.perf_counter()
                    run_error = ""
                    try:
                        dispatch, controller_summary = run_controller(
                            controller, data, params
                        )
                    except (RuntimeError, ValueError) as error:
                        run_error = f"{type(error).__name__}: {error}"
                        runtime = time.perf_counter() - run_started
                        row = {
                            "experiment_id": EXPERIMENT_ID,
                            "scenario_id": scenario_id,
                            "forecast_condition": condition,
                            "minimum_soc_pct": reserve_pct,
                            "controller": controller,
                            "run_status": "failed",
                            "run_error": run_error,
                            "runtime_seconds": runtime,
                            "terminal_soc_met": False,
                            "physical_validation_passed": False,
                        }
                        validation = {
                            "scenario_id": scenario_id,
                            "forecast_condition": condition,
                            "minimum_soc_pct": reserve_pct,
                            "controller": controller,
                            "physical_validation_passed": False,
                            "validation_errors": run_error,
                        }
                        registry = _registry_record(
                            scenario_id, condition, reserve, controller, params,
                            data, "failed", runtime, None, run_error,
                        )
                        summary_by_key[key] = row
                        validation_by_key[key] = validation
                        registry_by_key[key] = registry
                        _save_tables(
                            list(summary_by_key.values()),
                            list(validation_by_key.values()),
                            list(registry_by_key.values()),
                        )
                        LOGGER.error("%s failed: %s", key, run_error)
                        continue

                    runtime = time.perf_counter() - run_started
                    validation = validate_dispatch(dispatch, data, params)
                    metrics = _metrics(dispatch, data, params, controller_summary, validation)
                    dispatch = dispatch.copy()
                    dispatch["scenario_id"] = scenario_id
                    dispatch["forecast_condition"] = condition
                    dispatch["minimum_soc_policy_pct"] = reserve_pct
                    dispatch["controller"] = controller
                    dispatch["data_status"] = "SYNTHETIC_EXPERIMENTAL"

                    dispatch_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary_dispatch = dispatch_path.with_suffix(".csv.tmp")
                    dispatch.to_csv(temporary_dispatch, index=False)
                    temporary_dispatch.replace(dispatch_path)

                    row = {
                        "experiment_id": EXPERIMENT_ID,
                        "scenario_id": scenario_id,
                        "source_scenario_seed": seeds.get("source_scenario_seed"),
                        "source_forecast_seed_field": data.attrs.get(
                            "source_forecast_seed_field"
                        ),
                        "stage418_forecast_generation_seed": seeds.get(
                            "stage418_forecast_generation_seed"
                        ),
                        "dataset_version": DATASET_VERSION,
                        "dataset_file": data.attrs["input_path"],
                        "forecast_condition": condition,
                        "minimum_soc_pct": reserve_pct,
                        "controller": controller,
                        "controller_version": controller,
                        "data_status": "SYNTHETIC_EXPERIMENTAL",
                        "prediction_horizon_steps": HORIZON,
                        "terminal_soc_tolerance_pp": TERMINAL_TOLERANCE_PP,
                        "parameter_configuration_json": json.dumps(
                            _parameter_record(params), sort_keys=True
                        ),
                        "runtime_seconds": runtime,
                        "run_status": "completed",
                        "run_error": "",
                        "output_dispatch": str(dispatch_path.relative_to(ROOT)),
                        **metrics,
                        "physical_validation_passed": bool(
                            validation["physical_validation_passed"]
                        ),
                        "validation_errors": validation["validation_errors"],
                    }
                    validation_row = {
                        "scenario_id": scenario_id,
                        "source_scenario_seed": seeds.get("source_scenario_seed"),
                        "source_forecast_seed_field": data.attrs.get(
                            "source_forecast_seed_field"
                        ),
                        "stage418_forecast_generation_seed": seeds.get(
                            "stage418_forecast_generation_seed"
                        ),
                        "forecast_condition": condition,
                        "minimum_soc_pct": reserve_pct,
                        "controller": controller,
                        **validation,
                    }
                    registry = _registry_record(
                        scenario_id, condition, reserve, controller, params,
                        data, "completed", runtime, dispatch_path,
                    )
                    summary_by_key[key] = row
                    validation_by_key[key] = validation_row
                    registry_by_key[key] = registry
                    _save_tables(
                        list(summary_by_key.values()),
                        list(validation_by_key.values()),
                        list(registry_by_key.values()),
                    )
                    LOGGER.info(
                        "Run %d/%d %s physical=%s terminal=%s runtime=%.4f",
                        attempted, expected_runs, key,
                        validation["physical_validation_passed"],
                        metrics["terminal_soc_met"], runtime,
                    )
                    if attempted % 10 == 0:
                        print(
                            f"Completed {attempted}/{expected_runs} runs; "
                            f"latest={key}, physical="
                            f"{validation['physical_validation_passed']}, "
                            f"terminal={metrics['terminal_soc_met']}"
                        )

    summary_df = pd.DataFrame(summary_by_key.values())
    validation_df = pd.DataFrame(validation_by_key.values())
    if len(summary_df) != expected_runs or len(validation_df) != expected_runs:
        raise RuntimeError(
            f"Incomplete experiment: summary={len(summary_df)}/{expected_runs}, "
            f"validation={len(validation_df)}/{expected_runs}"
        )
    if summary_df.duplicated(
        ["scenario_id", "forecast_condition", "minimum_soc_pct", "controller"]
    ).any():
        raise RuntimeError("Duplicate run keys found in the Stage 4.21B summary")
    if (summary_df["run_status"] == "failed").any():
        raise RuntimeError(
            "One or more controller runs failed; inspect run_summary.csv and experiment.log."
        )

    _write_analysis(summary_df, validation_df)
    physical_passes = int(validation_df["physical_validation_passed"].sum())
    _atomic_json({
        "experiment_id": EXPERIMENT_ID,
        "status": (
            "completed"
            if physical_passes == expected_runs else "completed_with_validation_failures"
        ),
        "expected_runs": expected_runs,
        "completed_dispatches": int(len(summary_df)),
        "physical_validations_passed": physical_passes,
        "terminal_targets_met_by_controller": {
            controller: int(
                summary_df.loc[
                    summary_df["controller"] == controller, "terminal_soc_met"
                ].sum()
            )
            for controller in CONTROLLERS
        },
        "cost_eligible_pairs": int(
            _pairwise_comparisons(summary_df)["cost_comparison_eligible"].sum()
        ),
        "elapsed_seconds": time.perf_counter() - started_all,
        "manifest_sha256": manifest["manifest_sha256"],
    }, OUTPUT_DIR / "completion_status.json")
    LOGGER.info(
        "Finished: dispatches=%d physical_passes=%d elapsed_seconds=%.2f",
        len(summary_df), physical_passes, time.perf_counter() - started_all,
    )
    print(
        f"Stage 4.21B complete: {len(summary_df)}/{expected_runs} dispatches; "
        f"physical validation {physical_passes}/{expected_runs}; "
        f"outputs: {OUTPUT_DIR}"
    )
    if physical_passes != expected_runs:
        raise RuntimeError(
            "Stage 4.21B completed with physical validation failures; "
            "review validation_report.csv before interpreting results."
        )


if __name__ == "__main__":
    main()
