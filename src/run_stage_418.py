
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


# ============================================================
# STAGE 4.18B
# FORECAST UNCERTAINTY × BATTERY RESERVE ROBUSTNESS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_418"
OUTPUT_DIR = ROOT / "results" / "stage_418"

SCENARIO_COUNT = 20

FORECAST_CONDITIONS = [
    "perfect",
    "moderate",
    "severe",
]

MINIMUM_SOC_CASES = [0.20, 0.30, 0.40]

HORIZON = 12
TERMINAL_PENALTY = 0.25

TOL = 1e-5

BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 41801

EXPECTED_ROWS = 168

ACTUAL_COLUMNS = [
    "hour",
    "day",
    "hour_of_day",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
]

FORECAST_COLUMNS = [
    "pv_forecast_kw",
    "load_forecast_kw",
    "buy_price_forecast",
    "sell_price_forecast",
]

REQUIRED_INPUT_COLUMNS = (
    ACTUAL_COLUMNS + FORECAST_COLUMNS
)

REQUIRED_OUTPUT_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "charge_kw",
    "discharge_kw",
    "grid_import_kw",
    "grid_export_kw",
    "curtailment_kw",
    "soc_start_pct",
    "soc_end_pct",
    "power_balance_residual_kw",
    "pv_allocation_residual_kw",
    "battery_energy_residual_kwh",
]

METRICS = [
    "realized_operating_cost",
    "grid_import_kwh",
    "grid_export_kwh",
    "battery_throughput_kwh",
    "curtailment_kwh",
    "hours_at_minimum_soc",
    "minimum_observed_soc_pct",
    "maximum_observed_soc_pct",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def save_progress(all_runs, validation_rows):
    """Save incremental experiment progress."""

    if all_runs:
        pd.DataFrame(all_runs).to_csv(
            OUTPUT_DIR / "all_runs_summary.csv",
            index=False,
        )

    if validation_rows:
        pd.DataFrame(validation_rows).to_csv(
            OUTPUT_DIR / "validation_report.csv",
            index=False,
        )


def validate_numeric_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]

    if missing:
        raise ValueError(
            f"{label}: missing columns: {missing}"
        )

    values = df[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{label}: non-finite numeric values found"
        )


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_scenario(scenario_id):
    """
    Load perfect, moderate and severe forecast datasets.

    Verify that actual operating profiles are identical across
    all three forecast conditions.
    """

    datasets = {}

    for condition in FORECAST_CONDITIONS:

        input_file = (
            INPUT_DIR
            / f"scenario_{scenario_id:02d}"
            / f"{condition}.csv"
        )

        if not input_file.exists():
            raise FileNotFoundError(
                f"Missing input file: {input_file}"
            )

        df = pd.read_csv(input_file)

        validate_numeric_columns(
            df,
            REQUIRED_INPUT_COLUMNS,
            f"Scenario {scenario_id}, {condition}",
        )

        if len(df) != EXPECTED_ROWS:
            raise ValueError(
                f"Scenario {scenario_id}, {condition}: "
                f"expected {EXPECTED_ROWS} rows, got {len(df)}"
            )

        expected_hours = np.arange(EXPECTED_ROWS)

        if not np.array_equal(
            df["hour"].to_numpy(),
            expected_hours,
        ):
            raise ValueError(
                f"Scenario {scenario_id}, {condition}: "
                "invalid hourly sequence"
            )

        expected_days = np.repeat(
            np.arange(1, 8),
            24,
        )

        if not np.array_equal(
            df["day"].to_numpy(),
            expected_days,
        ):
            raise ValueError(
                f"Scenario {scenario_id}, {condition}: "
                "invalid daily sequence"
            )

        nonnegative_columns = [
            "pv_kw",
            "load_kw",
            "buy_price",
            "sell_price",
            "pv_forecast_kw",
            "load_forecast_kw",
            "buy_price_forecast",
            "sell_price_forecast",
        ]

        for col in nonnegative_columns:
            if (df[col] < 0).any():
                raise ValueError(
                    f"Scenario {scenario_id}, {condition}: "
                    f"negative values in {col}"
                )

        if "scenario_id" in df.columns:
            if not (df["scenario_id"] == scenario_id).all():
                raise ValueError(
                    f"Scenario ID mismatch in {input_file}"
                )

        if "forecast_condition" in df.columns:
            if not (
                df["forecast_condition"] == condition
            ).all():
                raise ValueError(
                    f"Forecast condition mismatch in {input_file}"
                )

        if "data_status" in df.columns:
            if not (
                df["data_status"] == "SYNTHETIC_EXPERIMENTAL"
            ).all():
                raise ValueError(
                    f"Unexpected data status in {input_file}"
                )

        datasets[condition] = df

    # --------------------------------------------------------
    # Critical paired-experiment check:
    # Actual operating conditions must be identical across
    # perfect, moderate and severe forecast files.
    # --------------------------------------------------------

    reference = datasets["perfect"]

    for condition in ["moderate", "severe"]:

        candidate = datasets[condition]

        for col in ACTUAL_COLUMNS:

            if not np.array_equal(
                reference[col].to_numpy(),
                candidate[col].to_numpy(),
            ):
                raise ValueError(
                    f"Actual profile mismatch: scenario "
                    f"{scenario_id}, column {col}, "
                    f"condition {condition}"
                )

    # Perfect forecasts must exactly equal actual values.
    perfect = datasets["perfect"]

    perfect_pairs = [
        ("pv_kw", "pv_forecast_kw"),
        ("load_kw", "load_forecast_kw"),
        ("buy_price", "buy_price_forecast"),
        ("sell_price", "sell_price_forecast"),
    ]

    for actual_col, forecast_col in perfect_pairs:

        if not np.array_equal(
            perfect[actual_col].to_numpy(),
            perfect[forecast_col].to_numpy(),
        ):
            raise ValueError(
                f"Perfect forecast mismatch: scenario "
                f"{scenario_id}, {forecast_col}"
            )

    return datasets


# ============================================================
# DISPATCH VALIDATION
# ============================================================

def validate_results(
    dispatch,
    input_df,
    scenario_id,
    condition,
    minimum_soc,
):
    errors = []

    label = (
        f"Scenario {scenario_id}, {condition}, "
        f"minimum SOC {minimum_soc:.0%}"
    )

    try:
        validate_numeric_columns(
            dispatch,
            REQUIRED_OUTPUT_COLUMNS,
            label,
        )

        if len(dispatch) != EXPECTED_ROWS:
            errors.append(
                f"Wrong dispatch length: {len(dispatch)}"
            )

        if not np.array_equal(
            dispatch["hour"].to_numpy(),
            input_df["hour"].to_numpy(),
        ):
            errors.append("Dispatch hour sequence mismatch")

        if "mpc_solver_status" in dispatch.columns:

            statuses = (
                dispatch["mpc_solver_status"]
                .astype(str)
                .unique()
            )

            if not all(status == "Optimal" for status in statuses):
                errors.append(
                    f"Non-optimal solver status: {statuses}"
                )

        # SOC physical limits
        soc_start = dispatch["soc_start_pct"].to_numpy()
        soc_end = dispatch["soc_end_pct"].to_numpy()

        if (soc_start < minimum_soc * 100 - TOL).any():
            errors.append("SOC start below minimum SOC")

        if (soc_end < minimum_soc * 100 - TOL).any():
            errors.append("SOC end below minimum SOC")

        if (soc_start > PARAMS["maximum_soc"] * 100 + TOL).any():
            errors.append("SOC start above maximum SOC")

        if (soc_end > PARAMS["maximum_soc"] * 100 + TOL).any():
            errors.append("SOC end above maximum SOC")

        if abs(
            soc_start[0] - PARAMS["initial_soc"] * 100
        ) > TOL:
            errors.append("Incorrect initial SOC")

        # SOC continuity
        continuity_error = np.max(
            np.abs(soc_start[1:] - soc_end[:-1])
        )

        if continuity_error > TOL:
            errors.append(
                f"SOC continuity error: {continuity_error}"
            )

        # Terminal SOC
        terminal_target = PARAMS["terminal_soc"] * 100

        if abs(soc_end[-1] - terminal_target) > TOL:
            errors.append(
                f"Terminal SOC mismatch: {soc_end[-1]:.6f}%"
            )

        # Battery power limits
        if (
            dispatch["charge_kw"]
            > PARAMS["max_charge_kw"] + TOL
        ).any():
            errors.append("Battery charge power limit exceeded")

        if (
            dispatch["discharge_kw"]
            > PARAMS["max_discharge_kw"] + TOL
        ).any():
            errors.append("Battery discharge power limit exceeded")

        # Grid power limits
        if (
            dispatch["grid_import_kw"]
            > PARAMS["grid_import_limit_kw"] + TOL
        ).any():
            errors.append("Grid import limit exceeded")

        if (
            dispatch["grid_export_kw"]
            > PARAMS["grid_export_limit_kw"] + TOL
        ).any():
            errors.append("Grid export limit exceeded")

        # Nonnegative curtailment
        if (dispatch["curtailment_kw"] < -TOL).any():
            errors.append("Negative PV curtailment")

        # No simultaneous battery charge/discharge
        simultaneous_battery = (
            (dispatch["charge_kw"] > TOL)
            & (dispatch["discharge_kw"] > TOL)
        )

        if simultaneous_battery.any():
            errors.append(
                "Simultaneous battery charging and discharging"
            )

        # No simultaneous grid import/export
        simultaneous_grid = (
            (dispatch["grid_import_kw"] > TOL)
            & (dispatch["grid_export_kw"] > TOL)
        )

        if simultaneous_grid.any():
            errors.append(
                "Simultaneous grid import and export"
            )

        # Battery-to-grid export prohibited
        if "battery_export_kw" in dispatch.columns:

            if (
                dispatch["battery_export_kw"].abs() > TOL
            ).any():
                errors.append(
                    "Battery-to-grid export detected"
                )

        # Energy-balance and allocation residuals
        residual_columns = [
            "power_balance_residual_kw",
            "pv_allocation_residual_kw",
            "battery_energy_residual_kwh",
        ]

        for col in residual_columns:

            maximum_error = float(
                dispatch[col].abs().max()
            )

            if maximum_error > TOL:
                errors.append(
                    f"{col} exceeds tolerance: {maximum_error}"
                )

        # Verify actual PV and load were retained
        for col in ["pv_kw", "load_kw"]:

            if not np.allclose(
                dispatch[col].to_numpy(),
                input_df[col].to_numpy(),
                atol=TOL,
                rtol=0,
            ):
                errors.append(
                    f"Actual {col} mismatch in dispatch"
                )

    except Exception as exc:
        errors.append(
            f"Validation exception: {str(exc)}"
        )

    return {
        "scenario_id": scenario_id,
        "forecast_condition": condition,
        "minimum_soc_pct": minimum_soc * 100,
        "validation_passed": len(errors) == 0,
        "validation_errors": " | ".join(errors),
    }


# ============================================================
# REALIZED OPERATING COST
# ============================================================

def calculate_cost_components(dispatch, input_df):
    """
    Calculate realized operating cost using actual tariffs.

    Current-hour actions are evaluated against actual tariffs.
    Forecast tariffs are not used to calculate realized cost.
    """

    dt = PARAMS["time_step_hours"]

    charge_cost = PARAMS["battery_throughput_cost"]
    curtailment_cost = PARAMS["curtailment_cost"]

    hourly = pd.DataFrame({
        "hour": input_df["hour"].to_numpy(),
        "day": input_df["day"].to_numpy(),
        "buy_price": input_df["buy_price"].to_numpy(),
        "sell_price": input_df["sell_price"].to_numpy(),
        "grid_import_kw": dispatch["grid_import_kw"].to_numpy(),
        "grid_export_kw": dispatch["grid_export_kw"].to_numpy(),
        "charge_kw": dispatch["charge_kw"].to_numpy(),
        "discharge_kw": dispatch["discharge_kw"].to_numpy(),
        "curtailment_kw": dispatch["curtailment_kw"].to_numpy(),
    })

    hourly["grid_purchase_cost"] = (
        hourly["grid_import_kw"]
        * hourly["buy_price"]
        * dt
    )

    hourly["grid_export_revenue"] = (
        hourly["grid_export_kw"]
        * hourly["sell_price"]
        * dt
    )

    hourly["battery_throughput_kwh"] = (
        hourly["charge_kw"]
        + hourly["discharge_kw"]
    ) * dt

    hourly["battery_throughput_cost"] = (
        hourly["battery_throughput_kwh"]
        * charge_cost
    )

    hourly["curtailment_kwh"] = (
        hourly["curtailment_kw"] * dt
    )

    hourly["curtailment_cost"] = (
        hourly["curtailment_kwh"]
        * curtailment_cost
    )

    hourly["realized_operating_cost"] = (
        hourly["grid_purchase_cost"]
        - hourly["grid_export_revenue"]
        + hourly["battery_throughput_cost"]
        + hourly["curtailment_cost"]
    )

    return hourly


# ============================================================
# DAILY SUMMARY
# ============================================================

def calculate_daily_summary(dispatch, hourly_cost):
    combined = dispatch.copy()

    combined["day"] = hourly_cost["day"].to_numpy()

    combined["realized_operating_cost"] = (
        hourly_cost["realized_operating_cost"].to_numpy()
    )

    combined["grid_purchase_cost"] = (
        hourly_cost["grid_purchase_cost"].to_numpy()
    )

    combined["grid_export_revenue"] = (
        hourly_cost["grid_export_revenue"].to_numpy()
    )

    combined["battery_throughput_kwh"] = (
        hourly_cost["battery_throughput_kwh"].to_numpy()
    )

    combined["curtailment_kwh"] = (
        hourly_cost["curtailment_kwh"].to_numpy()
    )

    daily = combined.groupby("day").agg(
        operating_cost=("realized_operating_cost", "sum"),
        grid_import_kwh=("grid_import_kw", "sum"),
        grid_export_kwh=("grid_export_kw", "sum"),
        battery_charge_kwh=("charge_kw", "sum"),
        battery_discharge_kwh=("discharge_kw", "sum"),
        battery_throughput_kwh=("battery_throughput_kwh", "sum"),
        curtailment_kwh=("curtailment_kwh", "sum"),
        minimum_soc_pct=("soc_end_pct", "min"),
        maximum_soc_pct=("soc_end_pct", "max"),
        starting_soc_pct=("soc_start_pct", "first"),
        ending_soc_pct=("soc_end_pct", "last"),
    ).reset_index()

    return daily


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================

def run_case(
    scenario_id,
    condition,
    minimum_soc,
    input_df,
):
    case_name = (
        f"scenario_{scenario_id:02d}/"
        f"{condition}/"
        f"minimum_soc_{int(minimum_soc * 100)}"
    )

    case_dir = OUTPUT_DIR / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    params = PARAMS.copy()
    params["minimum_soc"] = minimum_soc

    diagnostic_label = (
        f"stage418_s{scenario_id:02d}_"
        f"{condition}_soc{int(minimum_soc * 100)}"
    )

    start_time = time.time()

    result = run_mpc_ems(
        input_df.copy(),
        p=params,
        horizon=HORIZON,
        terminal_penalty=TERMINAL_PENALTY,
        diagnostic_label=diagnostic_label,
    )

    if not isinstance(result, tuple) or len(result) < 2:
        raise RuntimeError(
            "Unexpected return format from run_mpc_ems. "
            "Expected (dispatch, summary)."
        )

    dispatch = result[0].copy()

    runtime = time.time() - start_time

    # Attach scenario and forecast information for auditability.
    for col in REQUIRED_INPUT_COLUMNS:
        if col not in dispatch.columns:
            dispatch[col] = input_df[col].to_numpy()

    dispatch["scenario_id"] = scenario_id
    dispatch["forecast_condition"] = condition
    dispatch["minimum_soc_policy_pct"] = minimum_soc * 100
    dispatch["data_status"] = "SYNTHETIC_EXPERIMENTAL"

    validation = validate_results(
        dispatch,
        input_df,
        scenario_id,
        condition,
        minimum_soc,
    )

    validation["runtime_seconds"] = runtime

    if not validation["validation_passed"]:
        pd.DataFrame([validation]).to_csv(
            case_dir / "validation_failure.csv",
            index=False,
        )

        raise RuntimeError(
            f"Validation failed for {case_name}: "
            f"{validation['validation_errors']}"
        )

    hourly_cost = calculate_cost_components(
        dispatch,
        input_df,
    )

    daily_summary = calculate_daily_summary(
        dispatch,
        hourly_cost,
    )

    dt = PARAMS["time_step_hours"]

    summary = {
        "scenario_id": scenario_id,
        "forecast_condition": condition,
        "minimum_soc_pct": minimum_soc * 100,
        "horizon_hours": HORIZON,
        "terminal_penalty": TERMINAL_PENALTY,
        "runtime_seconds": runtime,
        "data_status": "SYNTHETIC_EXPERIMENTAL",

        "realized_operating_cost": float(
            hourly_cost["realized_operating_cost"].sum()
        ),

        "grid_import_kwh": float(
            dispatch["grid_import_kw"].sum() * dt
        ),

        "grid_export_kwh": float(
            dispatch["grid_export_kw"].sum() * dt
        ),

        "battery_charge_kwh": float(
            dispatch["charge_kw"].sum() * dt
        ),

        "battery_discharge_kwh": float(
            dispatch["discharge_kw"].sum() * dt
        ),

        "battery_throughput_kwh": float(
            (
                dispatch["charge_kw"]
                + dispatch["discharge_kw"]
            ).sum() * dt
        ),

        "curtailment_kwh": float(
            dispatch["curtailment_kw"].sum() * dt
        ),

        "hours_at_minimum_soc": int(
            (
                dispatch["soc_end_pct"]
                <= minimum_soc * 100 + TOL
            ).sum()
        ),

        "minimum_observed_soc_pct": float(
            dispatch["soc_end_pct"].min()
        ),

        "maximum_observed_soc_pct": float(
            dispatch["soc_end_pct"].max()
        ),

        "initial_soc_pct": float(
            dispatch["soc_start_pct"].iloc[0]
        ),

        "terminal_soc_pct": float(
            dispatch["soc_end_pct"].iloc[-1]
        ),

        "terminal_soc_target_pct": (
            PARAMS["terminal_soc"] * 100
        ),

        "validation_passed": True,
    }

    # Save each completed experiment independently.
    dispatch.to_csv(
        case_dir / "dispatch.csv",
        index=False,
    )

    hourly_cost.to_csv(
        case_dir / "hourly_cost.csv",
        index=False,
    )

    daily_summary.to_csv(
        case_dir / "daily_summary.csv",
        index=False,
    )

    pd.DataFrame([summary]).to_csv(
        case_dir / "summary.csv",
        index=False,
    )

    return summary, validation


# ============================================================
# BOOTSTRAP ANALYSIS
# ============================================================

def bootstrap_statistics(values, rng):
    """
    Paired bootstrap confidence interval for the mean difference.

    The bootstrap resamples scenario-level paired differences,
    not individual hourly observations.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n == 0:
        raise ValueError("No valid paired differences")

    observed_mean = float(np.mean(values))
    observed_sd = (
        float(np.std(values, ddof=1))
        if n > 1 else 0.0
    )

    samples = rng.choice(
        values,
        size=(BOOTSTRAP_ITERATIONS, n),
        replace=True,
    )

    bootstrap_means = samples.mean(axis=1)

    lower = float(
        np.percentile(bootstrap_means, 2.5)
    )

    upper = float(
        np.percentile(bootstrap_means, 97.5)
    )

    return {
        "n_pairs": n,
        "mean_difference": observed_mean,
        "standard_deviation": observed_sd,
        "ci_95_lower": lower,
        "ci_95_upper": upper,
        "minimum_difference": float(np.min(values)),
        "maximum_difference": float(np.max(values)),
        "positive_pairs": int(np.sum(values > 0)),
        "negative_pairs": int(np.sum(values < 0)),
        "zero_pairs": int(np.sum(np.isclose(values, 0))),
    }


def build_comparison(
    df,
    group_columns,
    pair_column,
    value_column,
    comparison_name,
    rng,
):
    """
    Build paired differences using scenario_id as the pairing key.
    """

    rows = []
    pair_rows = []

    for group_values, group in df.groupby(
        group_columns,
        dropna=False,
    ):

        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        group_info = dict(
            zip(group_columns, group_values)
        )

        pivot = group.pivot(
            index=pair_column,
            columns="comparison_label",
            values=value_column,
        )

        if not {"A", "B"}.issubset(pivot.columns):
            continue

        pivot = pivot.dropna(subset=["A", "B"])

        if len(pivot) == 0:
            continue

        differences = (
            pivot["B"] - pivot["A"]
        ).to_numpy()

        stats = bootstrap_statistics(
            differences,
            rng,
        )

        rows.append({
            **group_info,
            "comparison": comparison_name,
            "definition": "B minus A",
            **stats,
        })

        for scenario_id, row in pivot.iterrows():

            pair_rows.append({
                **group_info,
                "scenario_id": scenario_id,
                "comparison": comparison_name,
                "A_cost": float(row["A"]),
                "B_cost": float(row["B"]),
                "difference_B_minus_A": float(
                    row["B"] - row["A"]
                ),
            })

    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


# ============================================================
# PAIRED FORECAST-CONDITION COMPARISONS
# ============================================================

def analyze_forecast_effects(all_runs, rng):

    df = pd.DataFrame(all_runs)

    summary_rows = []
    pair_rows = []

    comparisons = [
        ("perfect", "moderate"),
        ("perfect", "severe"),
        ("moderate", "severe"),
    ]

    for reserve in MINIMUM_SOC_CASES:

        subset = df[
            np.isclose(
                df["minimum_soc_pct"],
                reserve * 100,
            )
        ]

        for condition_a, condition_b in comparisons:

            pivot = subset.pivot(
                index="scenario_id",
                columns="forecast_condition",
                values="realized_operating_cost",
            )

            pivot = pivot.dropna(
                subset=[condition_a, condition_b]
            )

            differences = (
                pivot[condition_b] - pivot[condition_a]
            ).to_numpy()

            stats = bootstrap_statistics(
                differences,
                rng,
            )

            summary_rows.append({
                "minimum_soc_pct": reserve * 100,
                "comparison": (
                    f"{condition_b}_minus_{condition_a}"
                ),
                "definition": "B minus A",
                **stats,
            })

            for scenario_id, row in pivot.iterrows():

                pair_rows.append({
                    "scenario_id": scenario_id,
                    "minimum_soc_pct": reserve * 100,
                    "condition_A": condition_a,
                    "condition_B": condition_b,
                    "cost_A": float(row[condition_a]),
                    "cost_B": float(row[condition_b]),
                    "difference_B_minus_A": float(
                        row[condition_b] - row[condition_a]
                    ),
                })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(pair_rows),
    )


# ============================================================
# PAIRED RESERVE-POLICY COMPARISONS
# ============================================================

def analyze_reserve_effects(all_runs, rng):

    df = pd.DataFrame(all_runs)

    summary_rows = []
    pair_rows = []

    reserve_comparisons = [
        (20, 30),
        (20, 40),
        (30, 40),
    ]

    for condition in FORECAST_CONDITIONS:

        subset = df[
            df["forecast_condition"] == condition
        ]

        for reserve_a, reserve_b in reserve_comparisons:

            pivot = subset.pivot(
                index="scenario_id",
                columns="minimum_soc_pct",
                values="realized_operating_cost",
            )

            pivot = pivot.dropna(
                subset=[reserve_a, reserve_b]
            )

            differences = (
                pivot[reserve_b] - pivot[reserve_a]
            ).to_numpy()

            stats = bootstrap_statistics(
                differences,
                rng,
            )

            summary_rows.append({
                "forecast_condition": condition,
                "comparison": (
                    f"{reserve_b}_minus_{reserve_a}"
                ),
                "definition": "Higher reserve minus lower reserve",
                **stats,
            })

            for scenario_id, row in pivot.iterrows():

                pair_rows.append({
                    "scenario_id": scenario_id,
                    "forecast_condition": condition,
                    "reserve_A_pct": reserve_a,
                    "reserve_B_pct": reserve_b,
                    "cost_A": float(row[reserve_a]),
                    "cost_B": float(row[reserve_b]),
                    "difference_B_minus_A": float(
                        row[reserve_b] - row[reserve_a]
                    ),
                })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(pair_rows),
    )


# ============================================================
# FORECAST × RESERVE INTERACTION
# ============================================================

def analyze_reserve_forecast_interactions(all_runs, rng):
    """
    Difference-in-differences:

    Interaction =
        (Higher-reserve cost - Lower-reserve cost)
        under uncertain forecasts
        minus
        (Higher-reserve cost - Lower-reserve cost)
        under perfect forecasts.

    Positive interaction means forecast uncertainty increases
    the additional operating cost associated with the higher
    reserve policy.
    """

    df = pd.DataFrame(all_runs)

    summary_rows = []
    pair_rows = []

    reserve_comparisons = [
        (20, 30),
        (20, 40),
        (30, 40),
    ]

    uncertain_conditions = [
        "moderate",
        "severe",
    ]

    for reserve_a, reserve_b in reserve_comparisons:

        for condition in uncertain_conditions:

            subset = df[
                df["forecast_condition"].isin(
                    ["perfect", condition]
                )
            ]

            pivot = subset.pivot_table(
                index="scenario_id",
                columns=[
                    "forecast_condition",
                    "minimum_soc_pct",
                ],
                values="realized_operating_cost",
                aggfunc="first",
            )

            required = [
                ("perfect", reserve_a),
                ("perfect", reserve_b),
                (condition, reserve_a),
                (condition, reserve_b),
            ]

            if not all(col in pivot.columns for col in required):
                raise ValueError(
                    "Missing values for interaction analysis: "
                    f"{condition}, {reserve_a}, {reserve_b}"
                )

            pivot = pivot.dropna(subset=required)

            perfect_reserve_premium = (
                pivot[("perfect", reserve_b)]
                - pivot[("perfect", reserve_a)]
            )

            uncertain_reserve_premium = (
                pivot[(condition, reserve_b)]
                - pivot[(condition, reserve_a)]
            )

            interaction = (
                uncertain_reserve_premium
                - perfect_reserve_premium
            ).to_numpy()

            stats = bootstrap_statistics(
                interaction,
                rng,
            )

            summary_rows.append({
                "forecast_condition": condition,
                "reserve_comparison": (
                    f"{reserve_b}_minus_{reserve_a}"
                ),
                "interaction_definition": (
                    "Reserve premium under uncertain forecasts "
                    "minus reserve premium under perfect forecasts"
                ),
                **stats,
            })

            for scenario_id, value in zip(
                pivot.index,
                interaction,
            ):

                pair_rows.append({
                    "scenario_id": scenario_id,
                    "forecast_condition": condition,
                    "reserve_A_pct": reserve_a,
                    "reserve_B_pct": reserve_b,
                    "reserve_premium_perfect": float(
                        perfect_reserve_premium.loc[scenario_id]
                    ),
                    "reserve_premium_uncertain": float(
                        uncertain_reserve_premium.loc[scenario_id]
                    ),
                    "interaction_difference": float(value),
                })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(pair_rows),
    )


# ============================================================
# DESCRIPTIVE POLICY STATISTICS
# ============================================================

def calculate_policy_statistics(all_runs):

    df = pd.DataFrame(all_runs)

    grouped = df.groupby(
        [
            "forecast_condition",
            "minimum_soc_pct",
        ]
    )

    statistics = grouped[METRICS].agg(
        ["mean", "std", "min", "max"]
    )

    statistics.columns = [
        f"{metric}_{stat}"
        for metric, stat in statistics.columns
    ]

    statistics = statistics.reset_index()

    return statistics


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    expected_runs = (
        SCENARIO_COUNT
        * len(FORECAST_CONDITIONS)
        * len(MINIMUM_SOC_CASES)
    )

    all_runs = []
    validation_rows = []

    completed = 0

    print("=" * 76)
    print("STAGE 4.18B — FORECAST UNCERTAINTY × BATTERY RESERVE")
    print("=" * 76)

    print(f"Scenarios: {SCENARIO_COUNT}")
    print(f"Forecast conditions: {FORECAST_CONDITIONS}")
    print(f"Minimum SOC policies: {MINIMUM_SOC_CASES}")
    print(f"MPC horizon: {HORIZON} hours")
    print(f"Terminal penalty: {TERMINAL_PENALTY}")
    print(f"Expected simulations: {expected_runs}")
    print()
    print("All input profiles will be checked for paired consistency.")
    print("Realized costs will use actual electricity tariffs.")
    print()

    experiment_start = time.time()

    try:

        for scenario_id in range(
            1,
            SCENARIO_COUNT + 1,
        ):

            print("-" * 76)
            print(
                f"LOADING SCENARIO {scenario_id:02d}/"
                f"{SCENARIO_COUNT:02d}"
            )

            datasets = load_scenario(scenario_id)

            for condition in FORECAST_CONDITIONS:

                input_df = datasets[condition]

                for minimum_soc in MINIMUM_SOC_CASES:

                    completed += 1

                    print(
                        f"\nRun {completed}/{expected_runs} | "
                        f"Scenario {scenario_id:02d} | "
                        f"{condition} | "
                        f"Minimum SOC {minimum_soc:.0%}"
                    )

                    summary, validation = run_case(
                        scenario_id,
                        condition,
                        minimum_soc,
                        input_df,
                    )

                    all_runs.append(summary)
                    validation_rows.append(validation)

                    save_progress(
                        all_runs,
                        validation_rows,
                    )

                    print(
                        f"  Cost: "
                        f"${summary['realized_operating_cost']:.6f}"
                    )

                    print(
                        f"  Grid import: "
                        f"{summary['grid_import_kwh']:.3f} kWh"
                    )

                    print(
                        f"  Throughput: "
                        f"{summary['battery_throughput_kwh']:.3f} kWh"
                    )

                    print(
                        f"  Terminal SOC: "
                        f"{summary['terminal_soc_pct']:.4f}%"
                    )

                    print(
                        f"  Runtime: "
                        f"{summary['runtime_seconds']:.2f} seconds"
                    )

                    print("  Validation: PASSED")

    except Exception as exc:

        save_progress(
            all_runs,
            validation_rows,
        )

        failure_file = OUTPUT_DIR / "experiment_failure.txt"

        with open(
            failure_file,
            "w",
            encoding="utf-8",
        ) as file:

            file.write(
                f"Stage 4.18B stopped after "
                f"{completed} attempted runs.\n\n"
            )

            file.write(str(exc))
            file.write("\n\n")
            file.write(traceback.format_exc())

        print("\n" + "=" * 76)
        print("STAGE 4.18B STOPPED")
        print("=" * 76)
        print(f"Completed runs before failure: {len(all_runs)}")
        print(f"Failure details: {failure_file}")
        print(f"Error: {exc}")

        raise

    # --------------------------------------------------------
    # COMPLETENESS AND VALIDATION GATE
    # --------------------------------------------------------

    if len(all_runs) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs, "
            f"completed {len(all_runs)}"
        )

    validation_df = pd.DataFrame(validation_rows)

    if len(validation_df) != expected_runs:
        raise RuntimeError(
            "Validation report is incomplete"
        )

    if not validation_df["validation_passed"].all():
        raise RuntimeError(
            "At least one simulation failed validation. "
            "Statistical analysis was not performed."
        )

    all_runs_df = pd.DataFrame(all_runs)

    expected_keys = expected_runs

    if all_runs_df.duplicated(
        [
            "scenario_id",
            "forecast_condition",
            "minimum_soc_pct",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate experiment keys detected"
        )

    if len(all_runs_df) != expected_keys:
        raise RuntimeError(
            "Experiment result count does not match expected count"
        )

    # --------------------------------------------------------
    # SAVE FINAL EXPERIMENT DATA
    # --------------------------------------------------------

    all_runs_df.to_csv(
        OUTPUT_DIR / "all_runs_summary.csv",
        index=False,
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False,
    )

    # --------------------------------------------------------
    # STATISTICAL ANALYSIS
    # --------------------------------------------------------

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    policy_statistics = calculate_policy_statistics(
        all_runs
    )

    policy_statistics.to_csv(
        OUTPUT_DIR
        / "forecast_condition_policy_statistics.csv",
        index=False,
    )

    forecast_summary, forecast_pairs = (
        analyze_forecast_effects(
            all_runs,
            rng,
        )
    )

    forecast_summary.to_csv(
        OUTPUT_DIR / "paired_forecast_comparisons.csv",
        index=False,
    )

    forecast_pairs.to_csv(
        OUTPUT_DIR / "paired_forecast_scenario_differences.csv",
        index=False,
    )

    reserve_summary, reserve_pairs = (
        analyze_reserve_effects(
            all_runs,
            rng,
        )
    )

    reserve_summary.to_csv(
        OUTPUT_DIR / "paired_reserve_comparisons.csv",
        index=False,
    )

    reserve_pairs.to_csv(
        OUTPUT_DIR / "paired_reserve_scenario_differences.csv",
        index=False,
    )

    interaction_summary, interaction_pairs = (
        analyze_reserve_forecast_interactions(
            all_runs,
            rng,
        )
    )

    interaction_summary.to_csv(
        OUTPUT_DIR / "reserve_forecast_interactions.csv",
        index=False,
    )

    interaction_pairs.to_csv(
        OUTPUT_DIR / "reserve_forecast_interaction_scenario_differences.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    total_runtime = time.time() - experiment_start

    print("\n" + "=" * 76)
    print("STAGE 4.18B COMPLETED SUCCESSFULLY")
    print("=" * 76)

    print(f"Completed simulations: {len(all_runs)}/{expected_runs}")
    print(
        f"Validation passed: "
        f"{validation_df['validation_passed'].sum()}/"
        f"{expected_runs}"
    )

    print(f"Total runtime: {total_runtime:.2f} seconds")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nFORECAST CONDITION × RESERVE POLICY STATISTICS")

    display_columns = [
        "forecast_condition",
        "minimum_soc_pct",
        "realized_operating_cost_mean",
        "realized_operating_cost_std",
        "grid_import_kwh_mean",
        "grid_export_kwh_mean",
        "battery_throughput_kwh_mean",
        "hours_at_minimum_soc_mean",
    ]

    print(
        policy_statistics[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\nPAIRED RESERVE COMPARISONS")

    print(
        reserve_summary[
            [
                "forecast_condition",
                "comparison",
                "n_pairs",
                "mean_difference",
                "ci_95_lower",
                "ci_95_upper",
                "positive_pairs",
                "negative_pairs",
            ]
        ].round(5).to_string(index=False)
    )

    print("\nRESERVE × FORECAST INTERACTIONS")

    print(
        interaction_summary[
            [
                "forecast_condition",
                "reserve_comparison",
                "n_pairs",
                "mean_difference",
                "ci_95_lower",
                "ci_95_upper",
                "positive_pairs",
                "negative_pairs",
            ]
        ].round(5).to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print("- all_runs_summary.csv")
    print("- validation_report.csv")
    print("- forecast_condition_policy_statistics.csv")
    print("- paired_forecast_comparisons.csv")
    print("- paired_forecast_scenario_differences.csv")
    print("- paired_reserve_comparisons.csv")
    print("- paired_reserve_scenario_differences.csv")
    print("- reserve_forecast_interactions.csv")
    print("- reserve_forecast_interaction_scenario_differences.csv")

    print("\nIMPORTANT:")
    print(
        "All profiles and forecast errors in this experiment "
        "are synthetic experimental data."
    )
    print(
        "Battery throughput is an operational proxy, "
        "not a validated battery degradation or lifetime metric."
    )

    print("=" * 76)


if __name__ == "__main__":
    main()
