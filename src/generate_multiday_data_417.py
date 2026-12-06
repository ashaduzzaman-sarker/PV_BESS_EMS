
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "sample_24h.csv"
OUTPUT_DIR = ROOT / "data" / "forecasts" / "stage_417"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Experimental design
N_SCENARIOS = 20
BASE_SEED = 41501

# Scenario 01 retains the Stage 4.15 daily conditions.
BASE_PV_FACTORS = np.array([
    1.00, 0.65, 1.10, 0.80, 0.55, 1.20, 0.90
])

BASE_LOAD_FACTORS = np.array([
    1.00, 1.05, 0.95, 1.10, 1.15, 0.98, 1.02
])

BASE_TARIFF_FACTORS = np.array([
    1.00, 0.98, 1.02, 1.05, 1.08, 0.97, 1.03
])

# Scenario-to-scenario operating-condition variability.
PV_FACTOR_SIGMA = 0.10
LOAD_FACTOR_SIGMA = 0.05
TARIFF_FACTOR_SIGMA = 0.05

PV_FACTOR_MIN = 0.40
PV_FACTOR_MAX = 1.50

LOAD_FACTOR_MIN = 0.75
LOAD_FACTOR_MAX = 1.30

TARIFF_FACTOR_MIN = 0.80
TARIFF_FACTOR_MAX = 1.25

# Forecast error assumptions retained from Stage 4.15.
PV_FORECAST_SIGMA = 0.08
LOAD_FORECAST_SIGMA = 0.04
TARIFF_FORECAST_SIGMA = 0.10

NIGHT_FALSE_POSITIVE_PROBABILITY = 0.35
NIGHT_FALSE_POSITIVE_MAX_KW = 0.25


def validate_base_data(base):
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
            f"Expected 24 hourly rows, found {len(base)}."
        )

    values = base[required].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Base dataset contains non-finite values.")

    nonnegative_columns = [
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
    ]

    for col in nonnegative_columns:
        if (base[col] < 0).any():
            raise ValueError(f"Negative values found in {col}.")

    return base


def generate_daily_factors(scenario_index, seed):
    """
    Scenario 01 exactly retains the Stage 4.15 daily factors.
    Scenarios 02-20 apply reproducible daily variations.
    """

    if scenario_index == 0:
        return (
            BASE_PV_FACTORS.copy(),
            BASE_LOAD_FACTORS.copy(),
            BASE_TARIFF_FACTORS.copy(),
        )

    factor_rng = np.random.default_rng(seed + 991)

    pv_factors = BASE_PV_FACTORS * factor_rng.normal(
        1.0, PV_FACTOR_SIGMA, 7
    )

    load_factors = BASE_LOAD_FACTORS * factor_rng.normal(
        1.0, LOAD_FACTOR_SIGMA, 7
    )

    tariff_factors = BASE_TARIFF_FACTORS * factor_rng.normal(
        1.0, TARIFF_FACTOR_SIGMA, 7
    )

    pv_factors = np.clip(
        pv_factors, PV_FACTOR_MIN, PV_FACTOR_MAX
    )

    load_factors = np.clip(
        load_factors, LOAD_FACTOR_MIN, LOAD_FACTOR_MAX
    )

    tariff_factors = np.clip(
        tariff_factors, TARIFF_FACTOR_MIN, TARIFF_FACTOR_MAX
    )

    return pv_factors, load_factors, tariff_factors


def generate_one_scenario(base, scenario_index):
    scenario_number = scenario_index + 1
    seed = BASE_SEED + scenario_index * 101

    rng = np.random.default_rng(seed)

    pv_factors, load_factors, tariff_factors = (
        generate_daily_factors(scenario_index, seed)
    )

    daily_frames = []

    for day_index in range(7):
        day = day_index + 1

        daily = base.copy()

        daily["scenario_id"] = scenario_number
        daily["scenario_seed"] = seed
        daily["day"] = day

        daily["hour_of_day"] = np.arange(24)

        daily["hour"] = np.arange(
            day_index * 24,
            (day_index + 1) * 24,
        )

        # Actual synthetic operating conditions.
        daily["pv_kw"] = (
            base["pv_kw"].to_numpy(dtype=float)
            * pv_factors[day_index]
        )

        daily["load_kw"] = (
            base["load_kw"].to_numpy(dtype=float)
            * load_factors[day_index]
        )

        daily["buy_price"] = (
            base["buy_price"].to_numpy(dtype=float)
            * tariff_factors[day_index]
        )

        daily["sell_price"] = (
            base["sell_price"].to_numpy(dtype=float)
            * tariff_factors[day_index]
        )

        # PV forecast.
        actual_pv = daily["pv_kw"].to_numpy(dtype=float)

        pv_error = rng.normal(
            0.0,
            PV_FORECAST_SIGMA,
            24,
        )

        pv_forecast = np.maximum(
            actual_pv * (1.0 + pv_error),
            0.0,
        )

        # Occasional false-positive nighttime PV forecasts.
        nighttime = actual_pv <= 1e-12

        false_positive_mask = (
            nighttime
            & (
                rng.random(24)
                < NIGHT_FALSE_POSITIVE_PROBABILITY
            )
        )

        if false_positive_mask.any():
            pv_forecast[false_positive_mask] = rng.uniform(
                0.05,
                NIGHT_FALSE_POSITIVE_MAX_KW,
                size=int(false_positive_mask.sum()),
            )

        # Load forecast.
        actual_load = daily["load_kw"].to_numpy(dtype=float)

        load_error = rng.normal(
            0.0,
            LOAD_FORECAST_SIGMA,
            24,
        )

        load_forecast = np.maximum(
            actual_load * (1.0 + load_error),
            0.0,
        )

        # Buy and sell tariff forecasts.
        actual_buy = daily["buy_price"].to_numpy(dtype=float)
        actual_sell = daily["sell_price"].to_numpy(dtype=float)

        buy_error = rng.normal(
            0.0,
            TARIFF_FORECAST_SIGMA,
            24,
        )

        sell_error = rng.normal(
            0.0,
            TARIFF_FORECAST_SIGMA,
            24,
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

        daily["pv_factor"] = pv_factors[day_index]
        daily["load_factor"] = load_factors[day_index]
        daily["tariff_factor"] = tariff_factors[day_index]

        daily["forecast_seed"] = seed
        daily["data_status"] = "SYNTHETIC_EXPERIMENTAL"

        daily_frames.append(daily)

    result = pd.concat(daily_frames, ignore_index=True)

    # Structural checks.
    if len(result) != 168:
        raise RuntimeError(
            f"Scenario {scenario_number}: expected 168 rows, "
            f"received {len(result)}."
        )

    if not np.array_equal(
        result["hour"].to_numpy(),
        np.arange(168),
    ):
        raise RuntimeError(
            f"Scenario {scenario_number}: hourly sequence is not continuous."
        )

    if result["day"].nunique() != 7:
        raise RuntimeError(
            f"Scenario {scenario_number}: expected seven days."
        )

    numeric_columns = [
        "pv_kw",
        "load_kw",
        "buy_price",
        "sell_price",
        "pv_forecast_kw",
        "load_forecast_kw",
        "buy_price_forecast",
        "sell_price_forecast",
    ]

    if not np.isfinite(
        result[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            f"Scenario {scenario_number}: non-finite values detected."
        )

    return result


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Base input file not found: {INPUT_FILE}"
        )

    base = pd.read_csv(INPUT_FILE)
    base = validate_base_data(base)

    scenario_summaries = []

    print("\n==========================================")
    print("STAGE 4.17A — MULTI-SCENARIO DATA GENERATION")
    print("==========================================")

    for scenario_index in range(N_SCENARIOS):
        scenario_number = scenario_index + 1

        result = generate_one_scenario(
            base,
            scenario_index,
        )

        output_file = OUTPUT_DIR / (
            f"scenario_{scenario_number:02d}.csv"
        )

        result.to_csv(output_file, index=False)

        summary = {
            "scenario_id": scenario_number,
            "seed": int(result["scenario_seed"].iloc[0]),
            "data_status": "SYNTHETIC_EXPERIMENTAL",
            "time_steps": len(result),
            "days": result["day"].nunique(),
            "pv_energy_kwh": result["pv_kw"].sum(),
            "load_energy_kwh": result["load_kw"].sum(),
            "peak_pv_kw": result["pv_kw"].max(),
            "peak_load_kw": result["load_kw"].max(),
            "mean_buy_price": result["buy_price"].mean(),
            "mean_sell_price": result["sell_price"].mean(),
            "pv_forecast_mae": np.mean(
                np.abs(
                    result["pv_kw"] - result["pv_forecast_kw"]
                )
            ),
            "load_forecast_mae": np.mean(
                np.abs(
                    result["load_kw"] - result["load_forecast_kw"]
                )
            ),
            "buy_forecast_mae": np.mean(
                np.abs(
                    result["buy_price"]
                    - result["buy_price_forecast"]
                )
            ),
            "sell_forecast_mae": np.mean(
                np.abs(
                    result["sell_price"]
                    - result["sell_price_forecast"]
                )
            ),
            "pv_factor_min": result["pv_factor"].min(),
            "pv_factor_max": result["pv_factor"].max(),
            "load_factor_min": result["load_factor"].min(),
            "load_factor_max": result["load_factor"].max(),
            "tariff_factor_min": result["tariff_factor"].min(),
            "tariff_factor_max": result["tariff_factor"].max(),
            "output_file": str(output_file),
        }

        scenario_summaries.append(summary)

        print(
            f"Scenario {scenario_number:02d}/{N_SCENARIOS}: "
            f"168 rows | "
            f"PV={summary['pv_energy_kwh']:.2f} kWh | "
            f"Load={summary['load_energy_kwh']:.2f} kWh | "
            f"Seed={summary['seed']}"
        )

    summary_df = pd.DataFrame(scenario_summaries)

    summary_file = OUTPUT_DIR / "scenario_generation_summary.csv"
    summary_df.to_csv(summary_file, index=False)

    print("\n==========================================")
    print("GENERATION COMPLETED")
    print("==========================================")
    print(f"Scenarios generated: {len(summary_df)}")
    print(f"Total hourly records: {len(summary_df) * 168}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary file: {summary_file}")

    print("\nScenario energy overview:")
    print(
        summary_df[
            [
                "scenario_id",
                "pv_energy_kwh",
                "load_energy_kwh",
                "pv_forecast_mae",
                "load_forecast_mae",
            ]
        ].to_string(index=False)
    )

    print("\nData status: SYNTHETIC_EXPERIMENTAL")
    print("Scenario 01 retains the Stage 4.15 operating factors.")
    print("Scenarios 02-20 use reproducible daily factor variations.")
    print("No SOC reset is encoded in these datasets.")


if __name__ == "__main__":
    main()
