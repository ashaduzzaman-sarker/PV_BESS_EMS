
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "data" / "sample_24h.csv"
OUTPUT_DIR = BASE_DIR / "data" / "forecasts"

SEED = 412
RNG = np.random.default_rng(SEED)

REQUIRED_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
]

# Synthetic forecast error settings.
# These are experimental assumptions, not measured accuracy.
FORECAST_CASES = {
    "perfect": {
        "pv_bias": 0.00,
        "pv_noise": 0.00,
        "load_bias": 0.00,
        "load_noise": 0.00,
    },
    "moderate": {
        "pv_bias": -0.05,
        "pv_noise": 0.08,
        "load_bias": 0.02,
        "load_noise": 0.03,
    },
    "severe": {
        "pv_bias": -0.15,
        "pv_noise": 0.15,
        "load_bias": 0.05,
        "load_noise": 0.07,
    },
}


def validate_input(df):
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Input dataset is empty.")

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not np.isfinite(
        df[REQUIRED_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Input contains non-finite values.")

    if (df["pv_kw"] < 0).any():
        raise ValueError("PV cannot be negative.")

    if (df["load_kw"] < 0).any():
        raise ValueError("Load cannot be negative.")

    if (df["buy_price"] < 0).any():
        raise ValueError("Buy price cannot be negative.")

    if (df["sell_price"] < 0).any():
        raise ValueError("Sell price cannot be negative.")

    if not df["hour"].is_monotonic_increasing:
        raise ValueError("Hours must be in chronological order.")

    if df["hour"].duplicated().any():
        raise ValueError("Duplicate hours detected.")

    return df.reset_index(drop=True)


def calculate_forecast_metrics(actual, forecast):
    error = forecast - actual

    nonzero = np.abs(actual) > 1e-9

    mape = (
        np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "mae_kw": float(np.mean(np.abs(error))),
        "rmse_kw": float(np.sqrt(np.mean(error ** 2))),
        "mape_percent_nonzero": float(mape),
        "mean_bias_kw": float(np.mean(error)),
    }


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(INPUT_FILE)
    base = validate_input(base)

    summary_rows = []

    for case_name, settings in FORECAST_CASES.items():

        # Independent reproducible errors for each case.
        rng = np.random.default_rng(
            SEED + list(FORECAST_CASES).index(case_name)
        )

        df = base.copy()

        pv_error_factor = (
            settings["pv_bias"]
            + rng.normal(
                0,
                settings["pv_noise"],
                len(df)
            )
        )

        load_error_factor = (
            settings["load_bias"]
            + rng.normal(
                0,
                settings["load_noise"],
                len(df)
            )
        )

        # Multiplicative forecast errors.
        # Zero actual PV remains zero in this initial experiment.
        df["pv_forecast_kw"] = np.maximum(
            0,
            df["pv_kw"] * (1 + pv_error_factor)
        )

        df["load_forecast_kw"] = np.maximum(
            0,
            df["load_kw"] * (1 + load_error_factor)
        )

        # Assume the published tariff schedule is known.
        # These are not uncertain price forecasts.
        df["buy_price_forecast"] = df["buy_price"]
        df["sell_price_forecast"] = df["sell_price"]

        # Keep errors for audit and evaluation.
        df["pv_forecast_error_kw"] = (
            df["pv_forecast_kw"] - df["pv_kw"]
        )

        df["load_forecast_error_kw"] = (
            df["load_forecast_kw"] - df["load_kw"]
        )

        df["forecast_case"] = case_name
        df["forecast_seed"] = SEED

        output_file = (
            OUTPUT_DIR / f"forecast_{case_name}.csv"
        )

        df.to_csv(output_file, index=False)

        pv_metrics = calculate_forecast_metrics(
            df["pv_kw"].to_numpy(),
            df["pv_forecast_kw"].to_numpy()
        )

        load_metrics = calculate_forecast_metrics(
            df["load_kw"].to_numpy(),
            df["load_forecast_kw"].to_numpy()
        )

        summary_rows.append({
            "forecast_case": case_name,
            "pv_mae_kw": pv_metrics["mae_kw"],
            "pv_rmse_kw": pv_metrics["rmse_kw"],
            "pv_mape_percent_nonzero":
                pv_metrics["mape_percent_nonzero"],
            "pv_mean_bias_kw": pv_metrics["mean_bias_kw"],
            "load_mae_kw": load_metrics["mae_kw"],
            "load_rmse_kw": load_metrics["rmse_kw"],
            "load_mape_percent_nonzero":
                load_metrics["mape_percent_nonzero"],
            "load_mean_bias_kw": load_metrics["mean_bias_kw"],
            "forecast_seed": SEED,
            "data_status": "SYNTHETIC_EXPERIMENTAL",
        })

        print(f"\nCreated: {output_file}")
        print(f"Forecast case: {case_name}")
        print(f"PV MAE: {pv_metrics['mae_kw']:.4f} kW")
        print(f"Load MAE: {load_metrics['mae_kw']:.4f} kW")

    summary = pd.DataFrame(summary_rows)

    summary_file = OUTPUT_DIR / "forecast_error_summary.csv"
    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 65)
    print("STAGE 4.12 — FORECAST DATA GENERATION COMPLETED")
    print("=" * 65)
    print(summary.to_string(index=False))
    print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()
