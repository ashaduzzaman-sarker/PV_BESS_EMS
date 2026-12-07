
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

STAGES = ["stage_415", "stage_416", "stage_417", "stage_418"]

OUTPUT = RESULTS / "stage_420" / "stage_420b_input_inventory.txt"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

lines = []

lines.append("STAGE 4.20B — INPUT INVENTORY")
lines.append("=" * 75)
lines.append(f"Project: {ROOT}")
lines.append("")

for stage in STAGES:
    folder = RESULTS / stage

    lines.append("")
    lines.append("=" * 75)
    lines.append(f"{stage.upper()}")
    lines.append("=" * 75)

    if not folder.exists():
        lines.append("STATUS: DIRECTORY NOT FOUND")
        continue

    csv_files = sorted(folder.rglob("*.csv"))

    if not csv_files:
        lines.append("No CSV files found.")
        continue

    lines.append(f"CSV files found: {len(csv_files)}")

    for path in csv_files:
        relative = path.relative_to(ROOT)

        lines.append("")
        lines.append("-" * 70)
        lines.append(f"FILE: {relative}")

        try:
            df = pd.read_csv(path, nrows=5)

            # Read the full file only to obtain its row count.
            # The actual records are not printed.
            full_df = pd.read_csv(path)

            lines.append(f"ROWS: {len(full_df)}")
            lines.append(f"COLUMNS: {len(full_df.columns)}")
            lines.append("COLUMN NAMES:")

            for column in full_df.columns:
                lines.append(f"  - {column}")

            lines.append("SAMPLE RECORDS (maximum 3):")

            sample = full_df.head(3).to_string(index=False)
            lines.append(sample)

        except Exception as exc:
            lines.append(f"READ ERROR: {exc}")

# Save report
OUTPUT.write_text("\n".join(lines), encoding="utf-8")

print("\nSTAGE 4.20B INPUT INVENTORY COMPLETED")
print("=" * 55)
print(f"Inventory report: {OUTPUT}")

for stage in STAGES:
    folder = RESULTS / stage
    if folder.exists():
        print(f"{stage}: {len(list(folder.rglob('*.csv')))} CSV files")
    else:
        print(f"{stage}: NOT FOUND")

print("\nOpen the inventory report and share its contents.")
