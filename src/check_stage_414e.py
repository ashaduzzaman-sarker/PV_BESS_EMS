
from pathlib import Path
import pandas as pd

folder = (
    Path(__file__).resolve().parents[1]
    / "data" / "forecasts" / "stage_414e"
)

files = [
    p for p in folder.glob("*.csv")
    if "_tariff_" in p.stem
]

print("Generated experiment files:", len(files))

required = [
    "buy_price",
    "sell_price",
    "buy_price_forecast",
    "sell_price_forecast",
]

for path in files:
    df = pd.read_csv(path)

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"{path.name}: missing {missing}")

    if not (
        (df["buy_price_forecast"] >= 0).all()
        and (df["sell_price_forecast"] >= 0).all()
    ):
        raise ValueError(f"Negative tariff forecast in {path.name}")

print("All tariff forecast files passed the structural checks.")

print("\nExample file:")
print(files[0].name)

print(
    pd.read_csv(files[0])[
        ["hour", "buy_price", "buy_price_forecast",
         "sell_price", "sell_price_forecast"]
    ].head(8).to_string(index=False)
)
