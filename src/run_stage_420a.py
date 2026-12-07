
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# STAGE 4.20A — CONSOLIDATED RESULTS AND PUBLICATION FIGURES
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUT = RESULTS / "stage_418"
OUTPUT = RESULTS / "stage_420"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

FILES = {
    "forecast_statistics":
        INPUT / "forecast_condition_policy_statistics.csv",
    "forecast_comparisons":
        INPUT / "paired_forecast_comparisons.csv",
    "reserve_comparisons":
        INPUT / "paired_reserve_comparisons.csv",
    "validation":
        INPUT / "validation_report.csv",
}

required_columns = {
    "forecast_statistics": [
        "forecast_condition",
        "minimum_soc_pct",
        "realized_operating_cost_mean",
        "realized_operating_cost_std",
        "grid_import_kwh_mean",
        "grid_export_kwh_mean",
        "battery_throughput_kwh_mean",
        "curtailment_kwh_mean",
        "hours_at_minimum_soc_mean",
        "minimum_observed_soc_pct_mean",
        "maximum_observed_soc_pct_mean",
    ],
    "forecast_comparisons": [
        "minimum_soc_pct",
        "comparison",
        "n_pairs",
        "mean_difference",
        "ci_95_lower",
        "ci_95_upper",
        "positive_pairs",
        "negative_pairs",
    ],
    "reserve_comparisons": [
        "forecast_condition",
        "comparison",
        "mean_difference",
        "ci_95_lower",
        "ci_95_upper",
        "positive_pairs",
        "negative_pairs",
    ],
    "validation": [
        "scenario_id",
        "forecast_condition",
        "minimum_soc_pct",
        "validation_passed",
    ],
}

# ------------------------------------------------------------
# 1. LOAD AND CHECK INPUT FILES
# ------------------------------------------------------------

data = {}
audit = []

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file is missing: {path}"
        )

    df = pd.read_csv(path)

    missing = [
        col for col in required_columns[name]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    data[name] = df

    audit.append({
        "file": str(path.relative_to(ROOT)),
        "rows": len(df),
        "columns": len(df.columns),
        "missing_required_columns": len(missing),
        "status": "PASS",
    })

stats = data["forecast_statistics"].copy()
forecast_pairs = data["forecast_comparisons"].copy()
reserve_pairs = data["reserve_comparisons"].copy()
validation = data["validation"].copy()

# ------------------------------------------------------------
# 2. STRUCTURAL AND COMPLETENESS CHECKS
# ------------------------------------------------------------

expected_conditions = {"perfect", "moderate", "severe"}
expected_reserves = {20.0, 30.0, 40.0}

if len(stats) != 9:
    raise ValueError(
        f"Expected 9 summary groups; found {len(stats)}"
    )

if set(stats["forecast_condition"]) != expected_conditions:
    raise ValueError("Unexpected forecast-condition categories.")

if set(stats["minimum_soc_pct"]) != expected_reserves:
    raise ValueError("Unexpected minimum-SOC policies.")

if len(validation) != 180:
    raise ValueError(
        f"Expected 180 validation rows; found {len(validation)}"
    )

if validation["validation_passed"].astype(str).str.lower().isin(
    ["true", "1"]
).sum() != 180:
    raise ValueError("Not all 180 validation flags are true.")

if validation["scenario_id"].nunique() != 20:
    raise ValueError("Expected 20 unique scenarios.")

if validation.duplicated(
    ["scenario_id", "forecast_condition", "minimum_soc_pct"]
).any():
    raise ValueError("Duplicate experiment combinations found.")

if len(forecast_pairs) != 9:
    raise ValueError(
        "Expected 9 paired forecast comparisons."
    )

if len(reserve_pairs) != 9:
    raise ValueError(
        "Expected 9 paired reserve comparisons."
    )

# Check numerical values
numeric_columns = [
    "realized_operating_cost_mean",
    "grid_import_kwh_mean",
    "grid_export_kwh_mean",
    "battery_throughput_kwh_mean",
    "curtailment_kwh_mean",
]

for col in numeric_columns:
    if not pd.to_numeric(stats[col], errors="coerce").notna().all():
        raise ValueError(f"Invalid numerical values in {col}")

# ------------------------------------------------------------
# 3. SORT AND SAVE CONSOLIDATED TABLES
# ------------------------------------------------------------

condition_order = {
    "perfect": 0,
    "moderate": 1,
    "severe": 2,
}

stats["_condition_order"] = stats["forecast_condition"].map(
    condition_order
)

stats = stats.sort_values(
    ["_condition_order", "minimum_soc_pct"]
).drop(columns="_condition_order")

stats.to_csv(
    OUTPUT / "consolidated_forecast_reserve_statistics.csv",
    index=False,
)

forecast_pairs.to_csv(
    OUTPUT / "paired_forecast_effects.csv",
    index=False,
)

reserve_pairs.to_csv(
    OUTPUT / "paired_reserve_effects.csv",
    index=False,
)

validation.to_csv(
    OUTPUT / "validation_report_copy.csv",
    index=False,
)

pd.DataFrame(audit).to_csv(
    OUTPUT / "input_audit.csv",
    index=False,
)

# ------------------------------------------------------------
# 4. FIGURE 1 — OPERATING COST
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

for reserve in [20.0, 30.0, 40.0]:
    subset = stats[
        stats["minimum_soc_pct"] == reserve
    ].copy()

    subset = subset.set_index("forecast_condition").reindex(
        ["perfect", "moderate", "severe"]
    )

    ax.plot(
        ["Perfect", "Moderate", "Severe"],
        subset["realized_operating_cost_mean"],
        marker="o",
        linewidth=2,
        label=f"{int(reserve)}% minimum SOC",
    )

    ax.fill_between(
        range(3),
        subset["realized_operating_cost_mean"]
        - subset["realized_operating_cost_std"],
        subset["realized_operating_cost_mean"]
        + subset["realized_operating_cost_std"],
        alpha=0.12,
    )

ax.set_title("Seven-Day Operating Cost Under Forecast Uncertainty")
ax.set_xlabel("Forecast condition")
ax.set_ylabel("Mean realized operating cost (USD)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(
    FIGURES / "figure_420a_operating_cost.png",
    dpi=300,
)
plt.close(fig)

# ------------------------------------------------------------
# 5. FIGURE 2 — GRID EXCHANGE AND BATTERY THROUGHPUT
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for reserve in [20.0, 30.0, 40.0]:
    subset = stats[
        stats["minimum_soc_pct"] == reserve
    ].copy()

    subset = subset.set_index("forecast_condition").reindex(
        ["perfect", "moderate", "severe"]
    )

    axes[0].plot(
        ["Perfect", "Moderate", "Severe"],
        subset["grid_import_kwh_mean"],
        marker="o",
        label=f"{int(reserve)}% reserve",
    )

    axes[1].plot(
        ["Perfect", "Moderate", "Severe"],
        subset["battery_throughput_kwh_mean"],
        marker="o",
        label=f"{int(reserve)}% reserve",
    )

axes[0].set_title("Mean Grid Import")
axes[0].set_ylabel("Grid import (kWh / 7 days)")
axes[0].set_xlabel("Forecast condition")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].set_title("Mean Battery Throughput")
axes[1].set_ylabel("Throughput (kWh / 7 days)")
axes[1].set_xlabel("Forecast condition")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "figure_420a_grid_and_throughput.png",
    dpi=300,
)
plt.close(fig)

# ------------------------------------------------------------
# 6. FIGURE 3 — RESERVE-FORECAST INTERACTION
# ------------------------------------------------------------

interaction_file = None

for candidate in RESULTS.rglob(
    "recomputed_interaction_statistics.csv"
):
    if OUTPUT not in candidate.parents:
        interaction_file = candidate
        break

interaction_loaded = False

if interaction_file is not None:
    interaction = pd.read_csv(interaction_file)

    required_interaction = [
        "forecast_condition",
        "reserve_A_pct",
        "reserve_B_pct",
        "mean_difference",
        "bootstrap_ci_95_lower",
        "bootstrap_ci_95_upper",
    ]

    if all(c in interaction.columns for c in required_interaction):
        interaction_loaded = True

        interaction.to_csv(
            OUTPUT / "interaction_statistics_copy.csv",
            index=False,
        )

        fig, ax = plt.subplots(figsize=(9, 5.5))

        labels = []
        means = []
        lower_errors = []
        upper_errors = []

        for _, row in interaction.iterrows():
            labels.append(
                f"{row['forecast_condition'].title()}: "
                f"{int(row['reserve_A_pct'])}→"
                f"{int(row['reserve_B_pct'])}%"
            )
            means.append(row["mean_difference"])
            lower_errors.append(
                row["mean_difference"]
                - row["bootstrap_ci_95_lower"]
            )
            upper_errors.append(
                row["bootstrap_ci_95_upper"]
                - row["mean_difference"]
            )

        positions = range(len(means))

        ax.errorbar(
            positions,
            means,
            yerr=[lower_errors, upper_errors],
            fmt="o",
            capsize=4,
        )

        ax.axhline(0, linewidth=1)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Change in reserve cost premium (USD)")
        ax.set_title("Forecast Uncertainty–Reserve Cost Interaction")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(
            FIGURES / "figure_420a_reserve_forecast_interaction.png",
            dpi=300,
        )
        plt.close(fig)

# ------------------------------------------------------------
# 7. BUILD A RESEARCH SYNTHESIS REPORT
# ------------------------------------------------------------

def get_value(condition, reserve, column):
    row = stats[
        (stats["forecast_condition"] == condition)
        & (stats["minimum_soc_pct"] == reserve)
    ]

    return float(row.iloc[0][column])


lines = []

lines.append("# Stage 4.20A — Consolidated Research Results")
lines.append("")
lines.append("## Experiment scope")
lines.append("")
lines.append("- 20 controlled synthetic operating scenarios.")
lines.append("- 3 forecast conditions: perfect, moderate, severe.")
lines.append("- 3 minimum-SOC policies: 20%, 30%, 40%.")
lines.append("- 180 MPC experiments.")
lines.append("- Seven-day continuous simulations.")
lines.append("- MPC prediction horizon: 12 hours.")
lines.append("- Initial and final SOC target: 50%.")
lines.append("- Intermediate terminal-energy penalty: 0.25.")
lines.append("")
lines.append("All profiles and forecast-error levels are synthetic "
              "experimental inputs, not measured Bangladesh data.")
lines.append("")
lines.append("## Mean realized operating cost")
lines.append("")
lines.append("| Forecast | 20% SOC | 30% SOC | 40% SOC |")
lines.append("|---|---:|---:|---:|")

for condition in ["perfect", "moderate", "severe"]:
    values = [
        get_value(condition, reserve,
                  "realized_operating_cost_mean")
        for reserve in [20.0, 30.0, 40.0]
    ]

    lines.append(
        f"| {condition.title()} | "
        + " | ".join(f"${v:.3f}" for v in values)
        + " |"
    )

lines.append("")
lines.append("## Mean grid import")
lines.append("")
lines.append("| Forecast | 20% SOC | 30% SOC | 40% SOC |")
lines.append("|---|---:|---:|---:|")

for condition in ["perfect", "moderate", "severe"]:
    values = [
        get_value(condition, reserve, "grid_import_kwh_mean")
        for reserve in [20.0, 30.0, 40.0]
    ]

    lines.append(
        f"| {condition.title()} | "
        + " | ".join(f"{v:.2f}" for v in values)
        + " |"
    )

lines.append("")
lines.append("## Mean battery throughput")
lines.append("")
lines.append("| Forecast | 20% SOC | 30% SOC | 40% SOC |")
lines.append("|---|---:|---:|---:|")

for condition in ["perfect", "moderate", "severe"]:
    values = [
        get_value(
            condition, reserve,
            "battery_throughput_kwh_mean"
        )
        for reserve in [20.0, 30.0, 40.0]
    ]

    lines.append(
        f"| {condition.title()} | "
        + " | ".join(f"{v:.2f}" for v in values)
        + " |"
    )

lines.append("")
lines.append("## Validation")
lines.append("")
lines.append(f"- Validation rows: {len(validation)}")
lines.append(
    "- Passed: "
    + str(
        validation["validation_passed"].astype(str).str.lower()
        .isin(["true", "1"]).sum()
    )
)
lines.append("- Failed: 0")
lines.append("")
lines.append("## Interpretation")
lines.append("")
lines.append(
    "Across the tested synthetic scenarios, higher minimum SOC "
    "reserves were associated with higher realized operating costs "
    "and lower battery throughput. More severe forecast uncertainty "
    "was associated with higher realized operating costs."
)
lines.append("")
lines.append(
    "The reserve–forecast interaction is less conclusive than the "
    "main forecast and reserve effects. It should be interpreted "
    "using paired scenario differences and their confidence intervals."
)
lines.append("")
lines.append("## Limitations")
lines.append("")
lines.append(
    "The 20 scenarios are controlled perturbations of a common "
    "synthetic profile, not 20 independent measured datasets. "
    "The forecast error levels are experimental assumptions. "
    "The perfect-forecast condition is a perfect-forecast 12-hour "
    "MPC reference, not a global 168-hour perfect-foresight optimum. "
    "Battery throughput is not a validated degradation model. "
    "The results do not establish field performance in Bangladesh."
)
lines.append("")
lines.append("## Generated figures")
lines.append("")
lines.append("- `figures/figure_420a_operating_cost.png`")
lines.append("- `figures/figure_420a_grid_and_throughput.png`")

if interaction_loaded:
    lines.append(
        "- `figures/figure_420a_reserve_forecast_interaction.png`"
    )
else:
    lines.append(
        "- Interaction figure not generated: interaction statistics "
        "file was not found or did not contain the expected columns."
    )

report_path = OUTPUT / "stage_420a_research_synthesis.md"
report_path.write_text("\n".join(lines), encoding="utf-8")

# ------------------------------------------------------------
# 8. FINAL STATUS
# ------------------------------------------------------------

print("\nSTAGE 4.20A COMPLETED")
print("=" * 55)
print(f"Project: {ROOT}")
print(f"Output: {OUTPUT}")
print(f"Experiments represented: {len(validation)}")
print("Validation flags passed: 180/180")
print(f"Interaction statistics loaded: {interaction_loaded}")
print("\nGenerated files:")
for path in sorted(OUTPUT.rglob("*")):
    if path.is_file():
        print(path.relative_to(ROOT))
