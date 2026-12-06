
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# STAGE 4.18A — FORECAST UNCERTAINTY DATA GENERATOR
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_417"
OUTPUT_DIR = ROOT / "data" / "forecasts" / "stage_418"

N_SCENARIOS = 20
BASE_SEED = 41800

# Forecast error assumptions (relative standard deviations)
FORECAST_LEVELS = {
    "perfect": {
        "pv_sigma": 0.00,
        "load_sigma": 0.00,
        "buy_sigma": 0.00,
        "sell_sigma": 0.00,
    },
    "moderate": {
        "pv_sigma": 0.08,
        "load_sigma": 0.04,
        "buy_sigma": 0.10,
        "sell_sigma": 0.10,
    },
    "severe": {
        "pv_sigma": 0.15,
        "load_sigma": 0.07,
        "buy_sigma": 0.15,
        "sell_sigma": 0.15,
    },
}

# Retain a small nighttime PV false-positive mechanism
NIGHT_FALSE_POSITIVE_PROBABILITY = 0.35
NIGHT_FALSE_POSITIVE_MAX_KW = 0.25

REQUIRED_COLUMNS = [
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


def validate_actual_data(df, scenario_id):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing:
        raise ValueError(
            f"Scenario {scenario_id}: missing columns {missing}"
        )

    if len(df) != 168:
        raise ValueError(
            f"Scenario {scenario_id}: expected 168 rows, got {len(df)}"
        )

    numeric = df[REQUIRED_COLUMNS].select_dtypes(
        include=[np.number]
    )

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(
            f"Scenario {scenario_id}: non-finite input values"
        )

    expected_hours = np.arange(168)

    if not np.array_equal(
        df["hour"].to_numpy(), expected_hours
    ):
        raise ValueError(
            f"Scenario {scenario_id}: unexpected hour sequence"
        )

    if not np.array_equal(
        df["day"].to_numpy(),
        np.repeat(np.arange(1, 8), 24),
    ):
        raise ValueError(
            f"Scenario {scenario_id}: unexpected day sequence"
        )

    nonnegative_columns = [
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    for col in nonnegative_columns:
        if (df[col] < 0).any():
            raise ValueError(
                f"Scenario {scenario_id}: negative values in {col}"
            )


def create_common_random_draws(scenario_id, n):
    """
    Generate one set of standardized random errors per scenario.
    The same draws are scaled for moderate and severe conditions.
    """
    rng = np.random.default_rng(
        BASE_SEED + scenario_id * 1009
    )

    draws = {
        "pv_z": rng.normal(0, 1, n),
        "load_z": rng.normal(0, 1, n),
        "buy_z": rng.normal(0, 1, n),
        "sell_z": rng.normal(0, 1, n),
    }

    # Same false-positive mask and magnitudes for both
    # imperfect forecast conditions.
    draws["night_false_positive_mask"] = (
        rng.random(n) < NIGHT_FALSE_POSITIVE_PROBABILITY
    )

    draws["night_false_positive_kw"] = (
        rng.uniform(0, NIGHT_FALSE_POSITIVE_MAX_KW, n)
    )

    return draws


def make_forecast(actual, z, sigma):
    forecast = actual * (1.0 + sigma * z)
    return np.maximum(forecast, 0.0)


def calculate_error_metrics(actual, forecast):
    error = forecast - actual

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
        "max_absolute_error": float(np.max(np.abs(error))),
    }


def generate_forecast_variant(
    actual_df,
    scenario_id,
    level_name,
    settings,
    draws,
):
    result = actual_df.copy()

    if level_name == "perfect":
        result["pv_forecast_kw"] = result["pv_kw"]
        result["load_forecast_kw"] = result["load_kw"]
        result["buy_price_forecast"] = result["buy_price"]
        result["sell_price_forecast"] = result["sell_price"]

    else:
        result["pv_forecast_kw"] = make_forecast(
            result["pv_kw"].to_numpy(),
            draws["pv_z"],
            settings["pv_sigma"],
        )

        result["load_forecast_kw"] = make_forecast(
            result["load_kw"].to_numpy(),
            draws["load_z"],
            settings["load_sigma"],
        )

        result["buy_price_forecast"] = make_forecast(
            result["buy_price"].to_numpy(),
            draws["buy_z"],
            settings["buy_sigma"],
        )

        result["sell_price_forecast"] = make_forecast(
            result["sell_price"].to_numpy(),
            draws["sell_z"],
            settings["sell_sigma"],
        )

        # Apply the same small nighttime false-positive
        # mechanism to both imperfect forecast levels.
        nighttime = result["pv_kw"].to_numpy() <= 1e-9

        false_positive = (
            nighttime
            & draws["night_false_positive_mask"]
        )

        result.loc[
            false_positive, "pv_forecast_kw"
        ] = draws["night_false_positive_kw"][false_positive]

    result["scenario_id"] = scenario_id
    result["forecast_condition"] = level_name
    result["data_status"] = "SYNTHETIC_EXPERIMENTAL"

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    generated_count = 0

    print("=" * 68)
    print("STAGE 4.18A — FORECAST DATA GENERATION")
    print("=" * 68)

    for scenario_id in range(1, N_SCENARIOS + 1):
        input_file = (
            INPUT_DIR / f"scenario_{scenario_id:02d}.csv"
        )

        if not input_file.exists():
            raise FileNotFoundError(
                f"Missing input scenario: {input_file}"
            )

        actual_df = pd.read_csv(input_file)
        validate_actual_data(actual_df, scenario_id)

        draws = create_common_random_draws(
            scenario_id,
            len(actual_df),
        )

        for level_name, settings in FORECAST_LEVELS.items():
            forecast_df = generate_forecast_variant(
                actual_df,
                scenario_id,
                level_name,
                settings,
                draws,
            )

            # Forecast structure and numerical checks
            if len(forecast_df) != 168:
                raise ValueError(
                    f"Wrong row count: scenario {scenario_id}, "
                    f"{level_name}"
                )

            if not np.isfinite(
                forecast_df[FORECAST_COLUMNS].to_numpy()
            ).all():
                raise ValueError(
                    f"Non-finite forecasts: scenario {scenario_id}, "
                    f"{level_name}"
                )

            if (
                forecast_df[FORECAST_COLUMNS] < 0
            ).any().any():
                raise ValueError(
                    f"Negative forecast: scenario {scenario_id}, "
                    f"{level_name}"
                )

            # Verify actual operating profiles were not changed
            for col in REQUIRED_COLUMNS:
                if not np.array_equal(
                    forecast_df[col].to_numpy(),
                    actual_df[col].to_numpy(),
                ):
                    raise ValueError(
                        f"Actual data changed: scenario {scenario_id}, "
                        f"{level_name}, column {col}"
                    )

            scenario_output_dir = (
                OUTPUT_DIR / f"scenario_{scenario_id:02d}"
            )
            scenario_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_file = (
                scenario_output_dir / f"{level_name}.csv"
            )

            forecast_df.to_csv(output_file, index=False)

            metrics = {
                "scenario_id": scenario_id,
                "forecast_condition": level_name,
                "input_file": str(input_file),
                "output_file": str(output_file),
                "data_status": "SYNTHETIC_EXPERIMENTAL",
                "time_steps": len(forecast_df),
                "pv_sigma": settings["pv_sigma"],
                "load_sigma": settings["load_sigma"],
                "buy_sigma": settings["buy_sigma"],
                "sell_sigma": settings["sell_sigma"],
            }

            for actual_col, forecast_col, prefix in [
                ("pv_kw", "pv_forecast_kw", "pv"),
                ("load_kw", "load_forecast_kw", "load"),
                ("buy_price", "buy_price_forecast", "buy_price"),
                ("sell_price", "sell_price_forecast", "sell_price"),
            ]:
                errors = calculate_error_metrics(
                    forecast_df[actual_col].to_numpy(),
                    forecast_df[forecast_col].to_numpy(),
                )

                for metric_name, value in errors.items():
                    metrics[f"{prefix}_{metric_name}"] = value

            summary_rows.append(metrics)
            generated_count += 1

            print(
                f"Generated {generated_count:02d}/60 | "
                f"Scenario {scenario_id:02d} | "
                f"{level_name}"
            )

    summary_df = pd.DataFrame(summary_rows)

    summary_file = (
        OUTPUT_DIR / "forecast_generation_summary.csv"
    )
    summary_df.to_csv(summary_file, index=False)

    # Final completeness checks
    expected_count = N_SCENARIOS * len(FORECAST_LEVELS)

    if generated_count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} datasets, "
            f"generated {generated_count}"
        )

    print("\n" + "=" * 68)
    print("STAGE 4.18A COMPLETED")
    print("=" * 68)
    print(f"Generated datasets: {generated_count}/{expected_count}")
    print(f"Scenarios: {N_SCENARIOS}")
    print(f"Forecast conditions: {len(FORECAST_LEVELS)}")
    print(f"Summary: {summary_file}")

    print("\nFORECAST ERROR SUMMARY")
    display_columns = [
        "forecast_condition",
        "pv_mae",
        "load_mae",
        "buy_price_mae",
        "sell_price_mae",
    ]

    print(
        summary_df.groupby("forecast_condition")[
            display_columns[1:]
        ].mean().round(5).to_string()
    )


if __name__ == "__main__":
    main()
