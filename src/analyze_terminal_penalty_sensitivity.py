"""Retrospective reward-scale screen using saved Stage 4.21B dispatch metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "stage_421B_v2_v3_1_comparison" / "run_summary.csv"
DEFAULT_OUTPUT = ROOT / "results" / "rl_terminal_penalty_sensitivity_v1"
PENALTY_WEIGHTS = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
REQUIRED_COLUMNS = (
    "scenario_id",
    "forecast_condition",
    "minimum_soc_pct",
    "controller",
    "run_status",
    "data_status",
    "realized_operating_cost",
    "terminal_soc_deviation_pp",
    "terminal_soc_tolerance_pp",
    "parameter_configuration_json",
    "physical_validation_passed",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_penalty_sensitivity(
    run_summary: pd.DataFrame,
    penalty_weights: Sequence[float] = PENALTY_WEIGHTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-run penalty contributions and controller/weight summaries.

    This revalues fixed dispatches only. It does not estimate how an RL policy
    would change in response to a different terminal reward.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in run_summary]
    if missing:
        raise ValueError(f"Run summary is missing required columns: {missing}")
    if run_summary.empty:
        raise ValueError("Run summary must contain completed controller runs")
    weights = tuple(float(weight) for weight in penalty_weights)
    if not weights:
        raise ValueError("At least one terminal penalty weight is required")
    if not np.isfinite(np.asarray(weights, dtype=float)).all():
        raise ValueError("Penalty weights must be finite")
    if any(weight < 0 for weight in weights):
        raise ValueError("Penalty weights must be nonnegative")

    data = run_summary.copy()
    if not (data["run_status"] == "completed").all():
        raise ValueError("Sensitivity input contains incomplete controller runs")
    if not (data["data_status"] == "SYNTHETIC_EXPERIMENTAL").all():
        raise ValueError("Expected Stage 4.18 synthetic experimental data")
    if not data["physical_validation_passed"].map(
        lambda value: isinstance(value, (bool, np.bool_)) and bool(value)
    ).all():
        raise ValueError("Sensitivity input contains physically invalid dispatches")
    if set(data["controller"].unique()) != {"v2", "v3_1"}:
        raise ValueError("Expected exactly the Stage 4.21B v2 and v3_1 controllers")

    numeric = data[[
        "scenario_id",
        "minimum_soc_pct",
        "realized_operating_cost",
        "terminal_soc_deviation_pp",
        "terminal_soc_tolerance_pp",
    ]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Sensitivity input contains non-finite numeric values")
    if (numeric["realized_operating_cost"] <= 0).any():
        raise ValueError("Operating costs must be positive for relative-scale analysis")

    capacities: list[float] = []
    for raw_config in data["parameter_configuration_json"]:
        config = json.loads(raw_config)
        capacity = float(config["battery_capacity_kwh"])
        if not np.isfinite(capacity) or capacity <= 0:
            raise ValueError("Battery capacity must be finite and positive")
        capacities.append(capacity)

    data["terminal_deviation_kwh"] = (
        numeric["terminal_soc_deviation_pp"].abs().to_numpy()
        * np.asarray(capacities, dtype=float)
        / 100.0
    )
    data["realized_operating_cost"] = numeric["realized_operating_cost"].to_numpy()
    data["terminal_soc_deviation_pp"] = numeric[
        "terminal_soc_deviation_pp"
    ].to_numpy()
    data["terminal_soc_tolerance_pp"] = numeric[
        "terminal_soc_tolerance_pp"
    ].to_numpy()
    if (data["terminal_soc_tolerance_pp"] < 0).any():
        raise ValueError("Terminal SOC tolerances must be nonnegative")
    data["terminal_target_met"] = (
        data["terminal_soc_deviation_pp"].abs()
        <= data["terminal_soc_tolerance_pp"]
    )

    run_rows: list[dict[str, object]] = []
    for weight in weights:
        penalty = weight * data["terminal_deviation_kwh"]
        rows = data[[
            "scenario_id",
            "forecast_condition",
            "minimum_soc_pct",
            "controller",
            "realized_operating_cost",
            "terminal_soc_deviation_pp",
            "terminal_deviation_kwh",
            "terminal_target_met",
        ]].copy()
        rows["penalty_weight_cost_units_per_kwh"] = weight
        rows["terminal_penalty_cost_units"] = penalty
        rows["penalty_as_percent_of_operating_cost"] = (
            100.0 * penalty / data["realized_operating_cost"]
        )
        run_rows.extend(rows.to_dict(orient="records"))

    per_run = pd.DataFrame(run_rows)
    summary = (
        per_run.groupby(
            ["controller", "penalty_weight_cost_units_per_kwh"],
            sort=True,
        )
        .agg(
            runs=("scenario_id", "size"),
            terminal_target_success_rate=("terminal_target_met", "mean"),
            mean_penalty_cost_units=("terminal_penalty_cost_units", "mean"),
            median_penalty_cost_units=("terminal_penalty_cost_units", "median"),
            p95_penalty_cost_units=(
                "terminal_penalty_cost_units",
                lambda values: values.quantile(0.95),
            ),
            maximum_penalty_cost_units=("terminal_penalty_cost_units", "max"),
            median_penalty_pct_operating_cost=(
                "penalty_as_percent_of_operating_cost", "median"
            ),
            p95_penalty_pct_operating_cost=(
                "penalty_as_percent_of_operating_cost",
                lambda values: values.quantile(0.95),
            ),
            maximum_penalty_pct_operating_cost=(
                "penalty_as_percent_of_operating_cost", "max"
            ),
        )
        .reset_index()
    )
    return per_run, summary


def run_analysis(input_path: Path, output_dir: Path) -> None:
    started = time.perf_counter()
    if not input_path.is_file():
        raise FileNotFoundError(f"Stage 4.21B summary not found: {input_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    source_manifest_path = input_path.parent / "run_manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(
            f"Stage 4.21B run manifest not found: {source_manifest_path}"
        )

    source = pd.read_csv(input_path)
    expected_keys = {
        (scenario_id, condition, reserve, controller)
        for scenario_id in range(1, 21)
        for condition in ("perfect", "moderate", "severe")
        for reserve in (20.0, 30.0, 40.0)
        for controller in ("v2", "v3_1")
    }
    key_columns = [
        "scenario_id",
        "forecast_condition",
        "minimum_soc_pct",
        "controller",
    ]
    if len(source) != len(expected_keys):
        raise ValueError(
            f"Expected {len(expected_keys)} Stage 4.21B rows, found {len(source)}"
        )
    actual_keys = set(
        source[key_columns].itertuples(index=False, name=None)
    )
    if actual_keys != expected_keys:
        raise ValueError("Stage 4.21B summary has missing or unexpected case keys")
    per_run, summary = calculate_penalty_sensitivity(source)
    output_dir.mkdir(parents=True, exist_ok=False)
    per_run.to_csv(output_dir / "penalty_sensitivity_by_run.csv", index=False)
    summary.to_csv(output_dir / "penalty_sensitivity_summary.csv", index=False)

    manifest = {
        "analysis_id": "rl_terminal_penalty_sensitivity_v1",
        "analysis_type": "retrospective fixed-dispatch reward-scale screen",
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "source_experiment_manifest_path": str(source_manifest_path),
        "source_experiment_manifest_sha256": sha256_file(source_manifest_path),
        "analysis_source_path": str(Path(__file__).resolve()),
        "analysis_source_sha256": sha256_file(Path(__file__).resolve()),
        "output_path": str(output_dir),
        "input_rows": int(len(source)),
        "controllers": sorted(source["controller"].unique().tolist()),
        "penalty_weights_cost_units_per_kwh": list(PENALTY_WEIGHTS),
        "penalty_definition": (
            "weight * abs(terminal SOC deviation in percentage points) "
            "* battery capacity kWh / 100"
        ),
        "dispatches_are_revalued_not_reoptimized": True,
        "does_not_measure_policy_response_or_RL_training": True,
        "runtime_seconds": time.perf_counter() - started,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"\nOutputs saved under: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    run_analysis(input_path, output_dir)


if __name__ == "__main__":
    main()
