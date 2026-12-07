
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# STAGE 4.20B
# CROSS-STAGE RESULTS INTEGRATION AND REPRODUCIBILITY AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "stage_420"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PATHS = {
    "stage415": RESULTS / "stage_415" / "seven_day_mpc_summary.csv",
    "stage416": RESULTS / "stage_416" / "reserve_sensitivity_comparison.csv",
    "stage417": RESULTS / "stage_417" / "all_runs_summary.csv",
    "stage417_pairs": RESULTS / "stage_417" / "paired_comparison_statistics.csv",
    "stage418": RESULTS / "stage_418" / "all_runs_summary.csv",
    "stage418_stats": RESULTS / "stage_418" / "forecast_condition_policy_statistics.csv",
    "stage418_forecast_pairs": RESULTS / "stage_418" / "paired_forecast_comparisons.csv",
    "stage418_reserve_pairs": RESULTS / "stage_418" / "paired_reserve_comparisons.csv",
    "stage418_interactions": RESULTS / "stage_418" / "reserve_forecast_interactions.csv",
}

def load_csv(key):
    path = PATHS[key]
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)

def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

def save_csv(df, filename):
    df.to_csv(OUT / filename, index=False)

# ------------------------------------------------------------
# 1. LOAD INPUTS
# ------------------------------------------------------------

d415 = load_csv("stage415")
d416 = load_csv("stage416")
d417 = load_csv("stage417")
d417_pairs = load_csv("stage417_pairs")
d418 = load_csv("stage418")
d418_stats = load_csv("stage418_stats")
d418_forecast_pairs = load_csv("stage418_forecast_pairs")
d418_reserve_pairs = load_csv("stage418_reserve_pairs")
d418_interactions = load_csv("stage418_interactions")

# ------------------------------------------------------------
# 2. REQUIRED SCHEMA CHECKS
# ------------------------------------------------------------

require_columns(d415, [
    "time_steps", "days", "realized_operating_cost",
    "grid_import_kwh", "grid_export_kwh",
    "battery_throughput_kwh", "curtailment_kwh",
    "initial_soc_pct", "final_soc_pct",
    "validation_pass",
], "Stage 4.15")

require_columns(d416, [
    "minimum_soc_setting_pct", "realized_operating_cost",
    "grid_import_kwh", "grid_export_kwh",
    "battery_throughput_kwh", "curtailment_kwh",
    "validation_pass",
], "Stage 4.16")

require_columns(d417, [
    "scenario_id", "minimum_soc_setting_pct",
    "realized_operating_cost", "grid_import_kwh",
    "grid_export_kwh", "battery_throughput_kwh",
    "curtailment_kwh", "validation_pass",
], "Stage 4.17")

require_columns(d417_pairs, [
    "comparison", "metric", "number_of_pairs",
    "mean_difference", "bootstrap_95ci_lower",
    "bootstrap_95ci_upper",
], "Stage 4.17 paired statistics")

require_columns(d418, [
    "scenario_id", "forecast_condition", "minimum_soc_pct",
    "realized_operating_cost", "grid_import_kwh",
    "grid_export_kwh", "battery_throughput_kwh",
    "curtailment_kwh", "validation_passed",
], "Stage 4.18")

require_columns(d418_stats, [
    "forecast_condition", "minimum_soc_pct",
    "realized_operating_cost_mean",
    "realized_operating_cost_std",
    "grid_import_kwh_mean", "grid_export_kwh_mean",
    "battery_throughput_kwh_mean", "curtailment_kwh_mean",
], "Stage 4.18 group statistics")

# ------------------------------------------------------------
# 3. EXPERIMENT COMPLETENESS AND VALIDATION
# ------------------------------------------------------------

checks = []

def add_check(name, observed, expected, passed, note=""):
    checks.append({
        "check": name,
        "observed": observed,
        "expected": expected,
        "passed": bool(passed),
        "note": note,
    })

add_check("Stage 4.15 summary rows", len(d415), 1, len(d415) == 1)
add_check("Stage 4.16 reserve policies", len(d416), 3, len(d416) == 3)
add_check("Stage 4.17 experiment rows", len(d417), 60, len(d417) == 60)
add_check("Stage 4.17 unique scenarios",
          d417["scenario_id"].nunique(), 20,
          d417["scenario_id"].nunique() == 20)
add_check("Stage 4.18 experiment rows", len(d418), 180,
          len(d418) == 180)
add_check("Stage 4.18 unique scenarios",
          d418["scenario_id"].nunique(), 20,
          d418["scenario_id"].nunique() == 20)

add_check("Stage 4.17 validation",
          int(d417["validation_pass"].astype(str).str.lower()
              .isin(["true", "1"]).sum()),
          60,
          d417["validation_pass"].astype(str).str.lower()
          .isin(["true", "1"]).sum() == 60)

add_check("Stage 4.18 validation",
          int(d418["validation_passed"].astype(str).str.lower()
              .isin(["true", "1"]).sum()),
          180,
          d418["validation_passed"].astype(str).str.lower()
          .isin(["true", "1"]).sum() == 180)

add_check("Stage 4.17 duplicate combinations",
          int(d417.duplicated(
              ["scenario_id", "minimum_soc_setting_pct"]
          ).sum()),
          0,
          not d417.duplicated(
              ["scenario_id", "minimum_soc_setting_pct"]
          ).any())

add_check("Stage 4.18 duplicate combinations",
          int(d418.duplicated(
              ["scenario_id", "forecast_condition", "minimum_soc_pct"]
          ).sum()),
          0,
          not d418.duplicated(
              ["scenario_id", "forecast_condition", "minimum_soc_pct"]
          ).any())

checks_df = pd.DataFrame(checks)
save_csv(checks_df, "stage_420b_completeness_audit.csv")

if not checks_df["passed"].all():
    raise RuntimeError(
        "Stage 4.20B stopped: one or more completeness checks failed."
    )

# ------------------------------------------------------------
# 4. CROSS-STAGE REPRODUCIBILITY
# Stage 4.15 vs Stage 4.16 20% vs Stage 4.17 Scenario 1 20%
# ------------------------------------------------------------

base = d415.iloc[0]
case416 = d416[d416["minimum_soc_setting_pct"] == 20.0]

case417 = d417[
    (d417["scenario_id"] == 1)
    & (d417["minimum_soc_setting_pct"] == 20.0)
]

if len(case416) != 1 or len(case417) != 1:
    raise RuntimeError("Cannot identify the expected reproduction cases.")

case416 = case416.iloc[0]
case417 = case417.iloc[0]

metrics = [
    "realized_operating_cost",
    "grid_import_kwh",
    "grid_export_kwh",
    "battery_throughput_kwh",
    "curtailment_kwh",
]

reproduction_rows = []

for metric in metrics:
    v415 = float(base[metric])
    v416 = float(case416[metric])
    v417 = float(case417[metric])

    reproduction_rows.append({
        "metric": metric,
        "stage_415": v415,
        "stage_416_20pct": v416,
        "stage_417_scenario01_20pct": v417,
        "stage415_vs_stage416_abs_difference": abs(v415 - v416),
        "stage415_vs_stage417_abs_difference": abs(v415 - v417),
        "stage416_vs_stage417_abs_difference": abs(v416 - v417),
        "tolerance": 1e-5,
        "reproduction_pass": (
            abs(v415 - v416) <= 1e-5
            and abs(v415 - v417) <= 1e-5
        ),
    })

reproduction = pd.DataFrame(reproduction_rows)
save_csv(reproduction, "stage_420b_reproduction_audit.csv")

# ------------------------------------------------------------
# 5. STAGE 4.17 POLICY STATISTICS
# ------------------------------------------------------------

metrics_417 = [
    "realized_operating_cost",
    "grid_import_kwh",
    "grid_export_kwh",
    "battery_throughput_kwh",
    "curtailment_kwh",
    "hours_at_minimum_soc",
]

available_metrics = [m for m in metrics_417 if m in d417.columns]

stats417 = (
    d417.groupby("minimum_soc_setting_pct")[available_metrics]
    .agg(["mean", "std", "min", "max"])
)

stats417.columns = [
    f"{metric}_{stat}" for metric, stat in stats417.columns
]
stats417 = stats417.reset_index()

save_csv(stats417, "stage_420b_stage417_policy_statistics.csv")

# ------------------------------------------------------------
# 6. STAGE 4.18 FORECAST AND RESERVE STATISTICS
# ------------------------------------------------------------

stats418 = d418_stats.copy()
save_csv(stats418, "stage_420b_stage418_forecast_reserve_statistics.csv")

save_csv(d417_pairs, "stage_420b_stage417_paired_statistics.csv")
save_csv(d418_forecast_pairs, "stage_420b_stage418_forecast_paired_statistics.csv")
save_csv(d418_reserve_pairs, "stage_420b_stage418_reserve_paired_statistics.csv")
save_csv(d418_interactions, "stage_420b_stage418_interaction_statistics.csv")

# ------------------------------------------------------------
# 7. COMBINED POLICY COMPARISON
# Stage 4.16 single profile and Stage 4.17 scenario means
# ------------------------------------------------------------

cross_stage = []

for _, row in d416.iterrows():
    cross_stage.append({
        "stage": "4.16_single_scenario",
        "forecast_condition": "original_synthetic_forecast",
        "minimum_soc_pct": row["minimum_soc_setting_pct"],
        "realized_operating_cost": row["realized_operating_cost"],
        "grid_import_kwh": row["grid_import_kwh"],
        "grid_export_kwh": row["grid_export_kwh"],
        "battery_throughput_kwh": row["battery_throughput_kwh"],
        "curtailment_kwh": row["curtailment_kwh"],
        "sample_size": 1,
    })

for reserve, group in d417.groupby("minimum_soc_setting_pct"):
    cross_stage.append({
        "stage": "4.17_twenty_scenario_mean",
        "forecast_condition": "mixed_synthetic_scenarios",
        "minimum_soc_pct": reserve,
        "realized_operating_cost": group["realized_operating_cost"].mean(),
        "grid_import_kwh": group["grid_import_kwh"].mean(),
        "grid_export_kwh": group["grid_export_kwh"].mean(),
        "battery_throughput_kwh": group["battery_throughput_kwh"].mean(),
        "curtailment_kwh": group["curtailment_kwh"].mean(),
        "sample_size": len(group),
    })

cross_stage_df = pd.DataFrame(cross_stage)
save_csv(cross_stage_df, "stage_420b_cross_stage_policy_comparison.csv")

# ------------------------------------------------------------
# 8. FIGURE A — STAGE 4.17 POLICY ROBUSTNESS
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 5.5))

ax.errorbar(
    stats417["minimum_soc_setting_pct"],
    stats417["realized_operating_cost_mean"],
    yerr=stats417["realized_operating_cost_std"],
    marker="o",
    capsize=5,
)

ax.set_title("Stage 4.17: Operating Cost Across 20 Scenarios")
ax.set_xlabel("Minimum SOC reserve (%)")
ax.set_ylabel("Seven-day realized operating cost (USD)")
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG / "figure_420b_stage417_policy_robustness.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 9. FIGURE B — STAGE 4.18 FORECAST EFFECT
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

condition_order = ["perfect", "moderate", "severe"]
reserve_order = [20.0, 30.0, 40.0]

for reserve in reserve_order:
    subset = stats418[
        stats418["minimum_soc_pct"] == reserve
    ].set_index("forecast_condition").reindex(condition_order)

    ax.plot(
        ["Perfect", "Moderate", "Severe"],
        subset["realized_operating_cost_mean"],
        marker="o",
        label=f"{int(reserve)}% reserve",
    )

ax.set_title("Stage 4.18: Forecast Uncertainty and Operating Cost")
ax.set_xlabel("Forecast condition")
ax.set_ylabel("Mean seven-day realized operating cost (USD)")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG / "figure_420b_stage418_forecast_effect.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 10. FIGURE C — REPRODUCTION AUDIT
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(reproduction))
width = 0.25

ax.bar(
    x - width,
    reproduction["stage_415"],
    width,
    label="Stage 4.15",
)
ax.bar(
    x,
    reproduction["stage_416_20pct"],
    width,
    label="Stage 4.16 (20%)",
)
ax.bar(
    x + width,
    reproduction["stage_417_scenario01_20pct"],
    width,
    label="Stage 4.17 (Scenario 1, 20%)",
)

ax.set_xticks(x)
ax.set_xticklabels(
    reproduction["metric"].str.replace("_", " "),
    rotation=25,
    ha="right",
)
ax.set_title("Reproduction Check Across Stages 4.15–4.17")
ax.set_ylabel("Metric value (mixed units; see labels)")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(FIG / "figure_420b_reproduction_check.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 11. RESEARCH SYNTHESIS
# ------------------------------------------------------------

lines = []

lines += [
    "# Stage 4.20B — Cross-Stage Research Synthesis",
    "",
    "## Experiment structure",
    "",
    "- Stage 4.15: one seven-day continuous synthetic MPC case.",
    "- Stage 4.16: three reserve policies on the same seven-day case.",
    "- Stage 4.17: 20 controlled synthetic scenarios and three reserve policies.",
    "- Stage 4.18: 20 scenarios, three forecast conditions, and three reserve policies.",
    "- Stage 4.19: statistical reproducibility audit.",
    "",
    "These stages are related experiments and must not be pooled as independent datasets.",
    "",
    "## Completeness audit",
    "",
    f"- Stage 4.15 summary rows: {len(d415)}",
    f"- Stage 4.16 policy rows: {len(d416)}",
    f"- Stage 4.17 runs: {len(d417)}",
    f"- Stage 4.18 runs: {len(d418)}",
    f"- Completeness checks passed: {int(checks_df['passed'].sum())}/{len(checks_df)}",
    "",
    "## Stage 4.17: Twenty-scenario reserve policy results",
    "",
    "| Minimum SOC | Mean cost (USD) | Cost SD | Mean grid import (kWh) | Mean throughput (kWh) |",
    "|---:|---:|---:|---:|---:|",
]

for _, row in stats417.iterrows():
    lines.append(
        f"| {row['minimum_soc_setting_pct']:.0f}% "
        f"| {row['realized_operating_cost_mean']:.4f} "
        f"| {row['realized_operating_cost_std']:.4f} "
        f"| {row['grid_import_kwh_mean']:.3f} "
        f"| {row['battery_throughput_kwh_mean']:.3f} |"
    )

lines += [
    "",
    "## Stage 4.18: Forecast uncertainty results",
    "",
    "| Forecast | Reserve | Mean cost (USD) | Cost SD | Mean grid import (kWh) | Mean throughput (kWh) |",
    "|---|---:|---:|---:|---:|---:|",
]

for _, row in stats418.sort_values(
    ["forecast_condition", "minimum_soc_pct"]
).iterrows():
    lines.append(
        f"| {row['forecast_condition']} "
        f"| {row['minimum_soc_pct']:.0f}% "
        f"| {row['realized_operating_cost_mean']:.4f} "
        f"| {row['realized_operating_cost_std']:.4f} "
        f"| {row['grid_import_kwh_mean']:.3f} "
        f"| {row['battery_throughput_kwh_mean']:.3f} |"
    )

lines += [
    "",
    "## Cross-stage reproduction",
    "",
    "| Metric | Stage 4.15 | Stage 4.16 (20%) | Stage 4.17 Scenario 1 (20%) | Pass |",
    "|---|---:|---:|---:|---|",
]

for _, row in reproduction.iterrows():
    lines.append(
        f"| {row['metric']} "
        f"| {row['stage_415']:.8f} "
        f"| {row['stage_416_20pct']:.8f} "
        f"| {row['stage_417_scenario01_20pct']:.8f} "
        f"| {row['reproduction_pass']} |"
    )

lines += [
    "",
    "## Interpretation",
    "",
    "The multi-scenario results provide a broader synthetic robustness assessment "
    "than the initial single-profile experiment. The forecast-condition experiment "
    "separately examines how assumed forecast errors affect MPC operating outcomes.",
    "",
    "The 20 scenarios are controlled perturbations of a common synthetic profile, "
    "not independent measured weather or demand records. Stage 4.15, 4.16, 4.17, "
    "and 4.18 therefore represent linked experimental stages, not independent "
    "samples that can be pooled to inflate the sample size.",
    "",
    "## Important limitations",
    "",
    "- Synthetic PV, load, tariff, and forecast error profiles.",
    "- Perfect forecast is a perfect-forecast 12-hour MPC reference, not a global "
    "168-hour perfect-foresight optimum.",
    "- No validated battery degradation or lifetime model.",
    "- Throughput is an operational proxy only.",
    "- No field validation with measured Bangladesh data.",
    "- Reserve sensitivity conclusions are conditional on the tested system, "
    "tariffs, and constraints.",
    "",
    "## Generated figures",
    "",
    "- `figures/figure_420b_stage417_policy_robustness.png`",
    "- `figures/figure_420b_stage418_forecast_effect.png`",
    "- `figures/figure_420b_reproduction_check.png`",
]

report = OUT / "stage_420b_cross_stage_synthesis.md"
report.write_text("\n".join(lines), encoding="utf-8")

# ------------------------------------------------------------
# 12. FINAL STATUS
# ------------------------------------------------------------

print("\nSTAGE 4.20B COMPLETED")
print("=" * 60)
print(f"Completeness checks: {int(checks_df['passed'].sum())}/{len(checks_df)}")
print(
    "Cross-stage reproduction:",
    int(reproduction["reproduction_pass"].sum()),
    "/",
    len(reproduction),
)
print(f"Report: {report}")

print("\nOUTPUT FILES:")
for path in sorted(OUT.rglob("*")):
    if path.is_file():
        print(path.relative_to(ROOT))
