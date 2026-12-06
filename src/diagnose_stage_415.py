
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DISPATCH_FILE = (
    ROOT / "results" / "stage_415"
    / "seven_day_mpc_dispatch.csv"
)

INPUT_FILE = (
    ROOT / "data" / "forecasts" / "stage_415"
    / "multiday_7day_forecast.csv"
)

OUTPUT_DIR = ROOT / "results" / "stage_415"

dispatch = pd.read_csv(DISPATCH_FILE)
data = pd.read_csv(INPUT_FILE)

if len(dispatch) != 168 or len(data) != 168:
    raise ValueError("Expected 168 hourly records.")

df = pd.concat(
    [
        data[[
            "day",
            "hour_of_day",
            "pv_kw",
            "load_kw",
            "buy_price",
            "sell_price",
        ]].reset_index(drop=True),

        dispatch[[
            "soc_start_pct",
            "soc_end_pct",
            "charge_kw",
            "discharge_kw",
            "grid_import_kw",
            "grid_export_kw",
        ]].reset_index(drop=True),
    ],
    axis=1,
)

# Create diagnostic columns directly in df.
df["soc_minimum_margin_pct"] = (
    df["soc_end_pct"] - 20.0
)

df["at_minimum_soc"] = (
    df["soc_end_pct"] <= 20.01
)

df["battery_net_power_kw"] = (
    df["charge_kw"] - df["discharge_kw"]
)

# ------------------------------------------------------------
# HOURLY SOC PROFILE
# ------------------------------------------------------------

hourly = df.copy()

hourly_path = OUTPUT_DIR / "hourly_soc_diagnostic_415.csv"
hourly.to_csv(hourly_path, index=False)

# ------------------------------------------------------------
# DAILY OPERATIONAL SUMMARY
# ------------------------------------------------------------

daily_rows = []

for day, group in df.groupby("day"):

    daily_rows.append({
        "day": int(day),

        "soc_start_pct": float(
            group["soc_start_pct"].iloc[0]
        ),

        "soc_end_pct": float(
            group["soc_end_pct"].iloc[-1]
        ),

        "soc_min_pct": float(
            min(
                group["soc_start_pct"].min(),
                group["soc_end_pct"].min(),
            )
        ),

        "soc_max_pct": float(
            max(
                group["soc_start_pct"].max(),
                group["soc_end_pct"].max(),
            )
        ),

        "hours_at_minimum_soc": int(
            group["at_minimum_soc"].sum()
        ),

        "battery_charge_kwh": float(
            group["charge_kw"].sum()
        ),

        "battery_discharge_kwh": float(
            group["discharge_kw"].sum()
        ),

        "grid_import_kwh": float(
            group["grid_import_kw"].sum()
        ),

        "grid_export_kwh": float(
            group["grid_export_kw"].sum()
        ),

        "pv_energy_kwh": float(
            group["pv_kw"].sum()
        ),

        "load_energy_kwh": float(
            group["load_kw"].sum()
        ),

        "mean_buy_price": float(
            group["buy_price"].mean()
        ),
    })

daily = pd.DataFrame(daily_rows)

daily_path = OUTPUT_DIR / "daily_soc_diagnostic_415.csv"
daily.to_csv(daily_path, index=False)

# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

print("\n======================================")
print("STAGE 4.15 SOC DIAGNOSTIC")
print("======================================")

print("\nDaily SOC and battery operation:")

print(daily.round(4).to_string(index=False))

print("\nTotal hourly intervals ending at minimum SOC:")
print(int(hourly["at_minimum_soc"].sum()))

print("\nHourly SOC trajectory:")

print(
    hourly[
        [
            "day",
            "hour_of_day",
            "soc_start_pct",
            "soc_end_pct",
            "charge_kw",
            "discharge_kw",
            "grid_import_kw",
        ]
    ].round(3).to_string(index=False)
)

print("\nSaved diagnostic files:")
print(hourly_path)
print(daily_path)
