
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "sample_24h.csv"
OUTPUT_DIR = ROOT / "data" / "forecasts" / "stage_415"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "multiday_7day_forecast.csv"

SEED = 41501

# Seven-day synthetic operating conditions.
PV_FACTORS = [
    1.00,  # Day 1: normal
    0.65,  # Day 2: cloudy
    1.10,  # Day 3: high solar
    0.80,  # Day 4: partly cloudy
    0.55,  # Day 5: low solar
    1.20,  # Day 6: high solar
    0.90,  # Day 7: slightly below normal
]

LOAD_FACTORS = [
    1.00,
    1.05,
    0.95,
    1.10,
    1.15,
    0.98,
    1.02,
]

TARIFF_FACTORS = [
    1.00,
    0.98,
    1.02,
    1.05,
    1.08,
    0.97,
    1.03,
]

PV_FORECAST_SIGMA = 0.08
LOAD_FORECAST_SIGMA = 0.04
TARIFF_FORECAST_SIGMA = 0.10

NIGHT_FALSE_POSITIVE_PROBABILITY = 0.35
NIGHT_FALSE_POSITIVE_MAX_KW = 0.25


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Base input file not found: {INPUT_FILE}"
        )

    base = pd.read_csv(INPUT_FILE)

    required = [
        "hour",
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    missing = [c for c in required if c not in base.columns]

    if missing:
        raise ValueError(
            f"Base dataset is missing columns: {missing}"
        )

    for col in required:
        base[col] = pd.to_numeric(base[col], errors="raise")

    if len(base) != 24:
        raise ValueError(
            f"Expected a 24-hour base profile, found {len(base)} rows."
        )

    if not np.isfinite(
        base[required].to_numpy(dtype=float)
    ).all():
        raise ValueError("Base dataset contains non-finite values.")

    if (
        (base["pv_kw"] < 0).any()
        or (base["load_kw"] < 0).any()
        or (base["buy_price"] < 0).any()
        or (base["sell_price"] < 0).any()
    ):
        raise ValueError("Negative base input values detected.")

    rng = np.random.default_rng(SEED)

    daily_frames = []

    for day_index in range(7):

        day = day_index + 1

        daily = base.copy()

        daily["day"] = day
        daily["hour_of_day"] = np.arange(24)
        daily["hour"] = np.arange(day_index * 24, (day_index + 1) * 24)

        # Actual synthetic operating conditions.
        daily["pv_kw"] = (
            base["pv_kw"].to_numpy(dtype=float)
            * PV_FACTORS[day_index]
        )

        daily["load_kw"] = (
            base["load_kw"].to_numpy(dtype=float)
            * LOAD_FACTORS[day_index]
        )

        daily["buy_price"] = (
            base["buy_price"].to_numpy(dtype=float)
            * TARIFF_FACTORS[day_index]
        )

        daily["sell_price"] = (
            base["sell_price"].to_numpy(dtype=float)
            * TARIFF_FACTORS[day_index]
        )

        # PV forecast.
        actual_pv = daily["pv_kw"].to_numpy(dtype=float)

        pv_error = rng.normal(
            loc=0.0,
            scale=PV_FORECAST_SIGMA,
            size=24,
        )

        pv_forecast = np.maximum(
            actual_pv * (1.0 + pv_error),
            0.0,
        )

        # Add occasional false-positive nighttime PV forecasts.
        nighttime = actual_pv <= 1e-12

        false_positive_mask = (
            nighttime
            & (
                rng.random(24)
                < NIGHT_FALSE_POSITIVE_PROBABILITY
            )
        )

        pv_forecast[false_positive_mask] = rng.uniform(
            0.05,
            NIGHT_FALSE_POSITIVE_MAX_KW,
            size=int(false_positive_mask.sum()),
        )

        # Load forecast.
        actual_load = daily["load_kw"].to_numpy(dtype=float)

        load_error = rng.normal(
            loc=0.0,
            scale=LOAD_FORECAST_SIGMA,
            size=24,
        )

        load_forecast = np.maximum(
            actual_load * (1.0 + load_error),
            0.0,
        )

        # Future tariff forecasts.
        actual_buy = daily["buy_price"].to_numpy(dtype=float)
        actual_sell = daily["sell_price"].to_numpy(dtype=float)

        buy_error = rng.normal(
            loc=0.0,
            scale=TARIFF_FORECAST_SIGMA,
            size=24,
        )

        sell_error = rng.normal(
            loc=0.0,
            scale=TARIFF_FORECAST_SIGMA,
            size=24,
        )

        buy_forecast = np.maximum(
            actual_buy * (1.0 + buy_error),
            0.0,
        )

        sell_forecast = np.maximum(
            actual_sell * (1.0 + sell_error),
            0.0,
        )

        daily["pv_forecast_kw"] = pv_forecast
        daily["load_forecast_kw"] = load_forecast
        daily["buy_price_forecast"] = buy_forecast
        daily["sell_price_forecast"] = sell_forecast

        daily["pv_factor"] = PV_FACTORS[day_index]
        daily["load_factor"] = LOAD_FACTORS[day_index]
        daily["tariff_factor"] = TARIFF_FACTORS[day_index]

        daily["forecast_seed"] = SEED
        daily["data_status"] = "SYNTHETIC_EXPERIMENTAL"

        daily_frames.append(daily)

    result = pd.concat(
        daily_frames,
        ignore_index=True,
    )

    # Check chronological continuity.
    if len(result) != 168:
        raise RuntimeError(
            f"Expected 168 hourly records, got {len(result)}."
        )

    if not np.array_equal(
        result["hour"].to_numpy(),
        np.arange(168),
    ):
        raise RuntimeError("Hourly sequence is not continuous.")

    result.to_csv(OUTPUT_FILE, index=False)

    print("\n======================================")
    print("STAGE 4.15A — DATA GENERATION")
    print("======================================")

    print(f"Output: {OUTPUT_FILE}")
    print(f"Days: {result['day'].nunique()}")
    print(f"Hourly records: {len(result)}")
    print(f"Random seed: {SEED}")

    print("\nDaily actual energy summary:")

    daily_summary = (
        result.groupby("day")
        .agg(
            pv_energy_kwh=("pv_kw", "sum"),
            load_energy_kwh=("load_kw", "sum"),
            peak_pv_kw=("pv_kw", "max"),
            peak_load_kw=("load_kw", "max"),
            mean_buy_price=("buy_price", "mean"),
            mean_sell_price=("sell_price", "mean"),
        )
        .reset_index()
    )

    print(daily_summary.to_string(index=False))

    print("\nTotal PV energy:",
          round(result["pv_kw"].sum(), 4), "kWh")

    print("Total load energy:",
          round(result["load_kw"].sum(), 4), "kWh")

    print("\nForecast MAE:")

    for actual, forecast in [
        ("pv_kw", "pv_forecast_kw"),
        ("load_kw", "load_forecast_kw"),
        ("buy_price", "buy_price_forecast"),
        ("sell_price", "sell_price_forecast"),
    ]:
        mae = np.mean(
            np.abs(result[forecast] - result[actual])
        )

        print(f"{forecast}: {mae:.6f}")

    print("\nData status: SYNTHETIC_EXPERIMENTAL")
    print("No battery SOC reset is encoded in this dataset.")


if __name__ == "__main__":
    main()
