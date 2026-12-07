
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# STAGE 4.19
# Statistical Reproducibility and Robustness Audit
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_418"
RESULTS_418 = ROOT / "results" / "stage_418"
OUTPUT_DIR = ROOT / "results" / "stage_419"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORECASTS = ["perfect", "moderate", "severe"]
RESERVES = [20.0, 30.0, 40.0]
SCENARIOS = list(range(1, 21))

BOOTSTRAP_REPS = 100_000
BOOTSTRAP_SEED = 41901
TOL = 1e-9

ACTUAL_COLUMNS = [
    "hour", "pv_kw", "load_kw", "buy_price", "sell_price"
]

KEYS = ["scenario_id", "forecast_condition", "minimum_soc_pct"]


def log(message):
    print(message)


def bootstrap_mean_ci(values, seed):
    """Paired scenario bootstrap percentile CI for the mean."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    samples = rng.choice(
        values,
        size=(BOOTSTRAP_REPS, len(values)),
        replace=True
    )
    means = samples.mean(axis=1)

    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975))
    )


def trimmed_mean(values, proportion=0.10):
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    trim = int(np.floor(n * proportion))

    if n - 2 * trim <= 0:
        return float(np.mean(values))

    return float(np.mean(values[trim:n-trim]))


def summarize_effect(values, label, seed):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    ci_low, ci_high = bootstrap_mean_ci(values, seed)

    loo_means = [
        float(np.mean(np.delete(values, i)))
        for i in range(len(values))
    ] if len(values) > 1 else [np.nan]

    return {
        "comparison": label,
        "n_scenarios": len(values),
        "mean_difference": float(np.mean(values)),
        "median_difference": float(np.median(values)),
        "trimmed_mean_10pct": trimmed_mean(values),
        "standard_deviation": float(np.std(values, ddof=1)),
        "bootstrap_ci_95_lower": ci_low,
        "bootstrap_ci_95_upper": ci_high,
        "minimum_difference": float(np.min(values)),
        "maximum_difference": float(np.max(values)),
        "positive_scenarios": int(np.sum(values > 0)),
        "negative_scenarios": int(np.sum(values < 0)),
        "zero_scenarios": int(np.sum(np.isclose(values, 0))),
        "loo_mean_min": float(np.min(loo_means)),
        "loo_mean_max": float(np.max(loo_means)),
    }


# ============================================================
# 1. LOAD AND CHECK SUMMARY FILES
# ============================================================

log("\nSTAGE 4.19 — STARTING AUDIT")

summary_path = RESULTS_418 / "all_runs_summary.csv"
validation_path = RESULTS_418 / "validation_report.csv"
interaction_path = (
    RESULTS_418 / "reserve_forecast_interaction_scenario_differences.csv"
)

for path in [summary_path, validation_path, interaction_path]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

runs = pd.read_csv(summary_path)
validation = pd.read_csv(validation_path)
stored_interactions = pd.read_csv(interaction_path)

required_run_columns = KEYS + [
    "realized_operating_cost",
    "validation_passed",
    "data_status",
    "horizon_hours",
    "terminal_penalty",
    "initial_soc_pct",
    "terminal_soc_pct",
    "terminal_soc_target_pct",
]

missing = [c for c in required_run_columns if c not in runs.columns]
if missing:
    raise ValueError(f"Missing columns in all_runs_summary.csv: {missing}")

if not set(KEYS).issubset(validation.columns):
    raise ValueError("Validation report is missing experiment key columns.")

# Normalize key columns
runs["scenario_id"] = runs["scenario_id"].astype(int)
validation["scenario_id"] = validation["scenario_id"].astype(int)
stored_interactions["scenario_id"] = (
    stored_interactions["scenario_id"].astype(int)
)

runs["minimum_soc_pct"] = runs["minimum_soc_pct"].astype(float)
validation["minimum_soc_pct"] = validation["minimum_soc_pct"].astype(float)

runs["forecast_condition"] = runs["forecast_condition"].str.lower()
validation["forecast_condition"] = validation["forecast_condition"].str.lower()
stored_interactions["forecast_condition"] = (
    stored_interactions["forecast_condition"].str.lower()
)

# Check expected experiment design
expected = pd.MultiIndex.from_product(
    [SCENARIOS, FORECASTS, RESERVES],
    names=KEYS
)
actual = pd.MultiIndex.from_frame(runs[KEYS])

missing_runs = expected.difference(actual)
extra_runs = actual.difference(expected)
duplicate_runs = runs.duplicated(KEYS).sum()

if len(runs) != 180 or len(missing_runs) or len(extra_runs) or duplicate_runs:
    raise RuntimeError(
        "Experiment completeness failure: "
        f"rows={len(runs)}, missing={len(missing_runs)}, "
        f"extra={len(extra_runs)}, duplicates={duplicate_runs}"
    )

if len(validation) != 180 or validation.duplicated(KEYS).any():
    raise RuntimeError("Validation report is incomplete or has duplicate keys.")

# Join validation report to summary
audit = runs.merge(
    validation[KEYS + ["validation_passed", "validation_errors"]],
    on=KEYS,
    how="left",
    suffixes=("_summary", "_report"),
    validate="one_to_one"
)

if audit["validation_passed_report"].isna().any():
    raise RuntimeError("Some summary runs have no matching validation record.")

if not audit["validation_passed_report"].astype(bool).all():
    raise RuntimeError("At least one run failed the independent report check.")

if not audit["validation_passed_summary"].astype(bool).all():
    raise RuntimeError("At least one run is marked failed in the summary.")

if audit["validation_errors"].fillna("").astype(str).str.strip().ne("").any():
    raise RuntimeError("Validation report contains recorded errors.")

if not runs["data_status"].astype(str).str.contains(
    "SYNTHETIC_EXPERIMENTAL", case=False
).all():
    raise RuntimeError("Unexpected or missing data-status labels.")

if not np.allclose(runs["horizon_hours"], 12):
    raise RuntimeError("Unexpected MPC horizon detected.")

if not np.allclose(runs["terminal_penalty"], 0.25):
    raise RuntimeError("Unexpected terminal penalty detected.")

if not np.allclose(runs["initial_soc_pct"], 50, atol=1e-4):
    raise RuntimeError("Initial SOC is inconsistent.")

if not np.allclose(
    runs["terminal_soc_pct"],
    runs["terminal_soc_target_pct"],
    atol=1e-4
):
    raise RuntimeError("One or more terminal SOC targets were not met.")

if not np.isfinite(runs["realized_operating_cost"]).all():
    raise RuntimeError("Non-finite operating cost detected.")

log("PASS: 180 unique runs and 180 validation records.")
log("PASS: All validation flags, solver-run metadata and SOC targets checked.")


# ============================================================
# 2. VERIFY ACTUAL INPUT PROFILES ARE IDENTICAL
# ============================================================

input_audit_rows = []

for scenario in SCENARIOS:
    scenario_folder = INPUT_DIR / f"scenario_{scenario:02d}"
    frames = {}

    for condition in FORECASTS:
        file_path = scenario_folder / f"{condition}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing forecast input: {file_path}")

        df = pd.read_csv(file_path)

        missing_cols = [c for c in ACTUAL_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"{file_path.name} missing actual columns: {missing_cols}"
            )

        if len(df) != 168:
            raise ValueError(
                f"{file_path} has {len(df)} rows; expected 168."
            )

        if not np.isfinite(df[ACTUAL_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite actual input in {file_path}")

        frames[condition] = df

    reference = frames["perfect"][ACTUAL_COLUMNS].to_numpy(dtype=float)

    for condition in ["moderate", "severe"]:
        candidate = frames[condition][ACTUAL_COLUMNS].to_numpy(dtype=float)

        if reference.shape != candidate.shape:
            raise RuntimeError(
                f"Actual profile shape mismatch: scenario {scenario}, {condition}"
            )

        max_diff = float(np.max(np.abs(reference - candidate)))

        input_audit_rows.append({
            "scenario_id": scenario,
            "comparison": f"{condition}_minus_perfect_actual_inputs",
            "rows_compared": len(reference),
            "maximum_absolute_difference": max_diff,
            "identical_within_tolerance": bool(
                np.allclose(reference, candidate, atol=TOL, rtol=0)
            )
        })

input_audit = pd.DataFrame(input_audit_rows)

if not input_audit["identical_within_tolerance"].all():
    input_audit.to_csv(
        OUTPUT_DIR / "actual_input_integrity_failures.csv",
        index=False
    )
    raise RuntimeError(
        "Actual input profiles differ across forecast conditions. "
        "See actual_input_integrity_failures.csv"
    )

input_audit.to_csv(
    OUTPUT_DIR / "actual_input_integrity_audit.csv",
    index=False
)

log("PASS: Actual PV, load, tariffs and hour indices match across conditions.")


# ============================================================
# 3. RECOMPUTE FORECAST CONDITION EFFECTS
# ============================================================

costs = runs.pivot(
    index=["scenario_id", "minimum_soc_pct"],
    columns="forecast_condition",
    values="realized_operating_cost"
)

forecast_effect_rows = []
seed_counter = BOOTSTRAP_SEED

for reserve in RESERVES:
    subset = costs.xs(reserve, level="minimum_soc_pct")

    for comparison, a, b in [
        ("moderate_minus_perfect", "perfect", "moderate"),
        ("severe_minus_perfect", "perfect", "severe"),
        ("severe_minus_moderate", "moderate", "severe"),
    ]:
        differences = (subset[b] - subset[a]).to_numpy()

        result = summarize_effect(
            differences,
            f"SOC_{int(reserve)}_{comparison}",
            seed_counter
        )
        result["minimum_soc_pct"] = reserve
        result["forecast_comparison"] = comparison
        forecast_effect_rows.append(result)
        seed_counter += 1

forecast_effects = pd.DataFrame(forecast_effect_rows)
forecast_effects.to_csv(
    OUTPUT_DIR / "recomputed_forecast_effects.csv",
    index=False
)


# ============================================================
# 4. RECOMPUTE RESERVE POLICY EFFECTS
# ============================================================

reserve_effect_rows = []

for condition in FORECASTS:
    subset = runs[runs["forecast_condition"] == condition].pivot(
        index="scenario_id",
        columns="minimum_soc_pct",
        values="realized_operating_cost"
    )

    for comparison, lower, higher in [
        ("30_minus_20", 20.0, 30.0),
        ("40_minus_20", 20.0, 40.0),
        ("40_minus_30", 30.0, 40.0),
    ]:
        differences = (subset[higher] - subset[lower]).to_numpy()

        result = summarize_effect(
            differences,
            f"{condition}_{comparison}",
            seed_counter
        )
        result["forecast_condition"] = condition
        result["reserve_comparison"] = comparison
        reserve_effect_rows.append(result)
        seed_counter += 1

reserve_effects = pd.DataFrame(reserve_effect_rows)
reserve_effects.to_csv(
    OUTPUT_DIR / "recomputed_reserve_effects.csv",
    index=False
)


# ============================================================
# 5. RECOMPUTE FORECAST-RESERVE INTERACTIONS
# ============================================================

interaction_rows = []

for condition in ["moderate", "severe"]:
    for reserve_a, reserve_b in [
        (20.0, 30.0),
        (20.0, 40.0),
        (30.0, 40.0),
    ]:
        scenario_differences = []

        for scenario in SCENARIOS:
            scenario_data = runs[
                runs["scenario_id"] == scenario
            ].set_index(["forecast_condition", "minimum_soc_pct"])

            perfect_premium = (
                scenario_data.loc[("perfect", reserve_b), "realized_operating_cost"]
                - scenario_data.loc[("perfect", reserve_a), "realized_operating_cost"]
            )

            uncertain_premium = (
                scenario_data.loc[(condition, reserve_b), "realized_operating_cost"]
                - scenario_data.loc[(condition, reserve_a), "realized_operating_cost"]
            )

            interaction = uncertain_premium - perfect_premium

            scenario_differences.append(interaction)

            interaction_rows.append({
                "scenario_id": scenario,
                "forecast_condition": condition,
                "reserve_A_pct": reserve_a,
                "reserve_B_pct": reserve_b,
                "reserve_premium_perfect": perfect_premium,
                "reserve_premium_uncertain": uncertain_premium,
                "interaction_difference": interaction
            })

        result = summarize_effect(
            scenario_differences,
            f"{condition}_{int(reserve_a)}_to_{int(reserve_b)}",
            seed_counter
        )
        result["forecast_condition"] = condition
        result["reserve_A_pct"] = reserve_a
        result["reserve_B_pct"] = reserve_b
        interaction_summary_rows.append(result) if False else None
        seed_counter += 1

interaction_detail = pd.DataFrame(interaction_rows)
interaction_detail.to_csv(
    OUTPUT_DIR / "recomputed_interaction_scenario_differences.csv",
    index=False
)

# Aggregate interaction statistics
interaction_summary_rows = []

for (condition, reserve_a, reserve_b), group in interaction_detail.groupby(
    ["forecast_condition", "reserve_A_pct", "reserve_B_pct"]
):
    result = summarize_effect(
        group["interaction_difference"].to_numpy(),
        f"{condition}_{int(reserve_a)}_to_{int(reserve_b)}",
        seed_counter
    )
    result["forecast_condition"] = condition
    result["reserve_A_pct"] = reserve_a
    result["reserve_B_pct"] = reserve_b
    interaction_summary_rows.append(result)
    seed_counter += 1

interaction_summary = pd.DataFrame(interaction_summary_rows)
interaction_summary.to_csv(
    OUTPUT_DIR / "recomputed_interaction_statistics.csv",
    index=False
)


# ============================================================
# 6. CROSS-CHECK STORED INTERACTION FILE
# ============================================================

stored_keys = [
    "scenario_id", "forecast_condition", "reserve_A_pct", "reserve_B_pct"
]

for col in ["reserve_A_pct", "reserve_B_pct"]:
    stored_interactions[col] = stored_interactions[col].astype(float)

comparison = interaction_detail.merge(
    stored_interactions[
        stored_keys + [
            "reserve_premium_perfect",
            "reserve_premium_uncertain",
            "interaction_difference"
        ]
    ],
    on=stored_keys,
    how="outer",
    suffixes=("_recomputed", "_stored"),
    indicator=True
)

if len(comparison) != 120 or not (comparison["_merge"] == "both").all():
    raise RuntimeError("Stored interaction file has missing or extra records.")

for col in [
    "reserve_premium_perfect",
    "reserve_premium_uncertain",
    "interaction_difference"
]:
    diff = np.abs(
        comparison[f"{col}_recomputed"] -
        comparison[f"{col}_stored"]
    )
    comparison[f"{col}_absolute_difference"] = diff

comparison.to_csv(
    OUTPUT_DIR / "interaction_reproducibility_check.csv",
    index=False
)

max_interaction_diff = comparison[
    [
        "reserve_premium_perfect_absolute_difference",
        "reserve_premium_uncertain_absolute_difference",
        "interaction_difference_absolute_difference"
    ]
].to_numpy().max()

if max_interaction_diff > 1e-7:
    raise RuntimeError(
        "Stored interaction results do not reproduce from all_runs_summary.csv."
    )

log("PASS: All 120 interaction records reproduced from operating costs.")


# ============================================================
# 7. SAVE A COMBINED AUDIT REPORT
# ============================================================

report_lines = [
    "STAGE 4.19 — STATISTICAL REPRODUCIBILITY AUDIT",
    "=" * 58,
    "",
    "EXPERIMENT COMPLETENESS",
    f"Summary rows: {len(runs)}",
    f"Validation rows: {len(validation)}",
    f"Unique experiment combinations: {runs[KEYS].drop_duplicates().shape[0]}",
    f"Validation passed: {int(audit['validation_passed_report'].sum())}/180",
    "",
    "INPUT INTEGRITY",
    f"Actual profile comparisons: {len(input_audit)}",
    "All actual profiles identical across forecast conditions: "
    f"{input_audit['identical_within_tolerance'].all()}",
    f"Maximum actual-input difference: "
    f"{input_audit['maximum_absolute_difference'].max():.12g}",
    "",
    "INTERACTION REPRODUCIBILITY",
    f"Interaction records checked: {len(comparison)}",
    f"Maximum stored-vs-recomputed difference: {max_interaction_diff:.12g}",
    "",
    "INTERACTION SUMMARY",
    interaction_summary[
        [
            "forecast_condition",
            "reserve_A_pct",
            "reserve_B_pct",
            "mean_difference",
            "median_difference",
            "bootstrap_ci_95_lower",
            "bootstrap_ci_95_upper",
            "positive_scenarios",
            "negative_scenarios",
            "loo_mean_min",
            "loo_mean_max"
        ]
    ].to_string(index=False),
    "",
    "OUTPUT FILES",
    "actual_input_integrity_audit.csv",
    "recomputed_forecast_effects.csv",
    "recomputed_reserve_effects.csv",
    "recomputed_interaction_scenario_differences.csv",
    "recomputed_interaction_statistics.csv",
    "interaction_reproducibility_check.csv",
]

report_path = OUTPUT_DIR / "stage_419_audit_report.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")

log("\nSTAGE 4.19 AUDIT COMPLETED")
log(f"Output folder: {OUTPUT_DIR}")
log(f"Audit report: {report_path}")
log("\nKey interaction results:")
print(
    interaction_summary[
        [
            "forecast_condition",
            "reserve_A_pct",
            "reserve_B_pct",
            "mean_difference",
            "bootstrap_ci_95_lower",
            "bootstrap_ci_95_upper",
            "positive_scenarios",
            "negative_scenarios"
        ]
    ].to_string(index=False)
)
