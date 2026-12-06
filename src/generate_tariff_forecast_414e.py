
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "forecasts" / "stage_414"
OUTPUT_DIR = ROOT / "data" / "forecasts" / "stage_414e"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLUMNS = [
    "hour",
    "pv_kw",
    "load_kw",
    "buy_price",
    "sell_price",
    "pv_forecast_kw",
    "load_forecast_kw",
]

# Relative forecast-error standard deviations.
TARIFF_LEVELS = {
    "perfect": 0.00,
    "moderate": 0.05,
    "severe": 0.15,
}

BASE_SEED = 14140


def calculate_metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    error = forecast - actual

    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    bias = float(np.mean(error))

    nonzero = np.abs(actual) > 1e-12

    if np.any(nonzero):
        mape = float(
            np.mean(
                np.abs(error[nonzero] / actual[nonzero])
            ) * 100
        )
    else:
        mape = np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "mape_percent": mape,
    }


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Forecast input directory not found: {INPUT_DIR}"
        )

    files = sorted(
        path for path in INPUT_DIR.glob("*.csv")
        if "moderate" in path.stem.lower()
        or "severe" in path.stem.lower()
    )

    if len(files) != 20:
        raise ValueError(
            f"Expected 20 PV/load forecast files, found {len(files)}. "
            "Check the Stage 4.14 input directory."
        )

    detailed_rows = []
    experiment_count = 0

    for file_index, input_path in enumerate(files):

        df = pd.read_csv(input_path)

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{input_path.name} is missing columns: {missing}"
            )

        for col in REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="raise")

        if not np.isfinite(
            df[REQUIRED_COLUMNS].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Non-finite input values found in {input_path.name}"
            )

        for level_index, (level, sigma) in enumerate(
            TARIFF_LEVELS.items()
        ):

            output = df.copy()

            seed = BASE_SEED + file_index * 100 + level_index
            rng = np.random.default_rng(seed)

            actual_buy = output["buy_price"].to_numpy(dtype=float)
            actual_sell = output["sell_price"].to_numpy(dtype=float)

            if sigma == 0:
                buy_forecast = actual_buy.copy()
                sell_forecast = actual_sell.copy()
            else:
                # Independent multiplicative errors for buy and sell prices.
                buy_error = rng.normal(
                    loc=0.0,
                    scale=sigma,
                    size=len(output),
                )

                sell_error = rng.normal(
                    loc=0.0,
                    scale=sigma,
                    size=len(output),
                )

                buy_forecast = np.maximum(
                    actual_buy * (1.0 + buy_error),
                    0.0,
                )

                sell_forecast = np.maximum(
                    actual_sell * (1.0 + sell_error),
                    0.0,
                )

            output["buy_price_forecast"] = buy_forecast
            output["sell_price_forecast"] = sell_forecast

            output["tariff_forecast_level"] = level
            output["tariff_forecast_seed"] = seed
            output["data_status"] = "SYNTHETIC_EXPERIMENTAL"

            output_name = (
                f"{input_path.stem}_tariff_{level}.csv"
            )

            output_path = OUTPUT_DIR / output_name
            output.to_csv(output_path, index=False)

            buy_metrics = calculate_metrics(
                actual_buy,
                buy_forecast,
            )

            sell_metrics = calculate_metrics(
                actual_sell,
                sell_forecast,
            )

            detailed_rows.append({
                "source_pv_load_file": input_path.name,
                "output_file": output_name,
                "pv_load_forecast_case": input_path.stem,
                "tariff_forecast_level": level,
                "tariff_error_sigma": sigma,
                "seed": seed,

                "buy_mae": buy_metrics["mae"],
                "buy_rmse": buy_metrics["rmse"],
                "buy_bias": buy_metrics["bias"],
                "buy_mape_percent": buy_metrics["mape_percent"],

                "sell_mae": sell_metrics["mae"],
                "sell_rmse": sell_metrics["rmse"],
                "sell_bias": sell_metrics["bias"],
                "sell_mape_percent": sell_metrics["mape_percent"],

                "data_status": "SYNTHETIC_EXPERIMENTAL",
            })

            experiment_count += 1

            print(
                f"Created: {output_name}"
            )

    summary = pd.DataFrame(detailed_rows)

    summary_path = (
        OUTPUT_DIR / "tariff_forecast_error_summary_414e.csv"
    )

    summary.to_csv(summary_path, index=False)

    grouped = (
        summary.groupby("tariff_forecast_level")
        .agg(
            experiments=("output_file", "count"),
            mean_buy_mae=("buy_mae", "mean"),
            mean_buy_rmse=("buy_rmse", "mean"),
            mean_buy_bias=("buy_bias", "mean"),
            mean_sell_mae=("sell_mae", "mean"),
            mean_sell_rmse=("sell_rmse", "mean"),
            mean_sell_bias=("sell_bias", "mean"),
        )
        .reset_index()
    )

    grouped_path = (
        OUTPUT_DIR / "tariff_forecast_group_summary_414e.csv"
    )

    grouped.to_csv(grouped_path, index=False)

    print("\n======================================")
    print("STAGE 4.14E DATA GENERATION COMPLETED")
    print("======================================")
    print(f"Source datasets: {len(files)}")
    print(f"Tariff forecast levels: {len(TARIFF_LEVELS)}")
    print(f"Generated experiments: {experiment_count}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Detailed summary: {summary_path}")
    print(f"Grouped summary: {grouped_path}")

    print("\nGrouped forecast error summary:")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
