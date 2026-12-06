
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "sample_24h.csv"
OUTPUT_DIR = ROOT / "data" / "forecasts" / "stage_414"

SEEDS = [101, 202, 303, 404, 505]

# Multiplicative forecast-error standard deviations.
ERROR_LEVELS = {
    "moderate": {
        "pv_sigma": 0.08,
        "load_sigma": 0.04,
    },
    "severe": {
        "pv_sigma": 0.15,
        "load_sigma": 0.07,
    },
}

# Nighttime false-positive PV forecast settings.
NIGHTTIME_FALSE_POSITIVE_PROBABILITY = 0.60
NIGHTTIME_FALSE_POSITIVE_MAX_KW = 0.40


def calculate_metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    error = forecast - actual

    nonzero = np.abs(actual) > 1e-9

    if nonzero.any():
        mape = (
            np.mean(
                np.abs(error[nonzero] / actual[nonzero])
            ) * 100
        )
    else:
        mape = np.nan

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mape_percent_nonzero": float(mape),
        "mean_bias": float(np.mean(error)),
    }


def generate_forecast(df, level, seed, nighttime_false_positive=False):

    rng = np.random.default_rng(seed)

    settings = ERROR_LEVELS[level]

    result = df.copy()

    actual_pv = result["pv_kw"].to_numpy(dtype=float)
    actual_load = result["load_kw"].to_numpy(dtype=float)

    # Multiplicative forecast errors.
    pv_error = rng.normal(
        loc=0.0,
        scale=settings["pv_sigma"],
        size=len(result),
    )

    load_error = rng.normal(
        loc=0.0,
        scale=settings["load_sigma"],
        size=len(result),
    )

    pv_forecast = actual_pv * (1.0 + pv_error)
    load_forecast = actual_load * (1.0 + load_error)

    pv_forecast = np.maximum(pv_forecast, 0.0)
    load_forecast = np.maximum(load_forecast, 0.0)

    # Optional false-positive PV forecasts during zero-generation hours.
    false_positive_hours = 0

    if nighttime_false_positive:

        nighttime_mask = actual_pv <= 1e-9

        random_events = (
            rng.random(len(result))
            < NIGHTTIME_FALSE_POSITIVE_PROBABILITY
        )

        false_positive_mask = nighttime_mask & random_events

        false_positive_values = rng.uniform(
            low=0.05,
            high=NIGHTTIME_FALSE_POSITIVE_MAX_KW,
            size=len(result),
        )

        pv_forecast[false_positive_mask] = (
            false_positive_values[false_positive_mask]
        )

        false_positive_hours = int(false_positive_mask.sum())

    result["pv_forecast_kw"] = pv_forecast
    result["load_forecast_kw"] = load_forecast

    # Keep tariff forecasts equal to actual tariffs in this experiment.
    # MPC currently uses actual operating tariffs, not tariff forecasts.
    result["buy_price_forecast"] = result["buy_price"]
    result["sell_price_forecast"] = result["sell_price"]

    result["forecast_seed"] = seed
    result["forecast_level"] = level
    result["nighttime_false_positive"] = nighttime_false_positive
    result["false_positive_pv_hours"] = false_positive_hours
    result["data_status"] = "SYNTHETIC_EXPERIMENTAL"

    pv_metrics = calculate_metrics(actual_pv, pv_forecast)
    load_metrics = calculate_metrics(actual_load, load_forecast)

    summary = {
        "forecast_level": level,
        "seed": seed,
        "nighttime_false_positive": nighttime_false_positive,
        "false_positive_pv_hours": false_positive_hours,
        "pv_mae_kw": pv_metrics["mae"],
        "pv_rmse_kw": pv_metrics["rmse"],
        "pv_mape_percent_nonzero": pv_metrics["mape_percent_nonzero"],
        "pv_mean_bias_kw": pv_metrics["mean_bias"],
        "load_mae_kw": load_metrics["mae"],
        "load_rmse_kw": load_metrics["rmse"],
        "load_mape_percent_nonzero": load_metrics["mape_percent_nonzero"],
        "load_mean_bias_kw": load_metrics["mean_bias"],
        "data_status": "SYNTHETIC_EXPERIMENTAL",
    }

    return result, summary


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Base dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "hour",
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Base dataset is missing columns: {missing}")

    if df.empty:
        raise ValueError("Base dataset is empty.")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Base dataset contains NaN or infinite values.")

    if (df[["pv_kw", "load_kw"]] < 0).any().any():
        raise ValueError("Actual PV and load must be nonnegative.")

    summaries = []
    generated_count = 0

    print("=" * 75)
    print("STAGE 4.14 — SYNTHETIC FORECAST ROBUSTNESS DATA GENERATION")
    print("=" * 75)

    print(f"Input: {INPUT_FILE}")
    print(f"Rows: {len(df)}")

    for level in ["moderate", "severe"]:

        for seed in SEEDS:

            for false_positive in [False, True]:

                suffix = "night_fp" if false_positive else "standard"

                case_name = f"{level}_seed{seed}_{suffix}"

                forecast_df, summary = generate_forecast(
                    df=df,
                    level=level,
                    seed=seed,
                    nighttime_false_positive=false_positive,
                )

                output_file = (
                    OUTPUT_DIR / f"forecast_{case_name}.csv"
                )

                forecast_df.to_csv(output_file, index=False)

                summary["forecast_case"] = case_name
                summaries.append(summary)

                generated_count += 1

                print(
                    f"{case_name}: "
                    f"PV MAE={summary['pv_mae_kw']:.4f} kW, "
                    f"Load MAE={summary['load_mae_kw']:.4f} kW, "
                    f"Nighttime false-positive hours="
                    f"{summary['false_positive_pv_hours']}"
                )

    summary_df = pd.DataFrame(summaries)

    summary_file = OUTPUT_DIR / "forecast_error_summary_414.csv"

    summary_df.to_csv(summary_file, index=False)

    print("\n" + "=" * 75)
    print("FORECAST GENERATION COMPLETE")
    print("=" * 75)

    print(f"Generated datasets: {generated_count}")
    print(f"Saved forecast directory: {OUTPUT_DIR}")
    print(f"Saved error summary: {summary_file}")

    print("\nForecast error summary:")
    print(
        summary_df[
            [
                "forecast_case",
                "pv_mae_kw",
                "pv_rmse_kw",
                "load_mae_kw",
                "load_rmse_kw",
                "false_positive_pv_hours",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
