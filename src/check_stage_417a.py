from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OLD_FILE = ROOT / "data" / "forecasts" / "stage_415" / "multiday_7day_forecast.csv"
NEW_FILE = ROOT / "data" / "forecasts" / "stage_417" / "scenario_01.csv"

old = pd.read_csv(OLD_FILE)
new = pd.read_csv(NEW_FILE)

print("=" * 65)
print("STAGE 4.17A — SCENARIO 01 REPRODUCTION CHECK")
print("=" * 65)

print(f"Stage 4.15 rows: {len(old)}")
print(f"Stage 4.17 Scenario 01 rows: {len(new)}")

if len(old) != 168 or len(new) != 168:
    raise ValueError("Expected exactly 168 hourly records in both datasets.")

common = [c for c in old.columns if c in new.columns]
missing = [c for c in old.columns if c not in new.columns]

if not common:
    raise ValueError("No shared columns found.")

print(f"\nShared columns checked: {len(common)}")
print(f"Columns in Stage 4.15 but absent in Scenario 01: {missing}")

all_passed = True
numeric_results = []

for col in common:
    a = old[col]
    b = new[col]

    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        av = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
        bv = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)

        if not np.array_equal(np.isnan(av), np.isnan(bv)):
            passed = False
            max_diff = np.inf
        else:
            valid = ~np.isnan(av)
            max_diff = (
                float(np.max(np.abs(av[valid] - bv[valid])))
                if valid.any() else 0.0
            )
            passed = max_diff <= 1e-10

        numeric_results.append((col, max_diff, passed))
    else:
        passed = a.astype(str).equals(b.astype(str))
        max_diff = None

    status = "PASS" if passed else "FAIL"
    print(f"{status}: {col}" + (
        f" | max absolute difference = {max_diff:.12g}"
        if max_diff is not None else ""
    ))

    if not passed:
        all_passed = False

print("\n" + "=" * 65)
if all_passed and not missing:
    print("RESULT: PASS — all Stage 4.15 columns reproduced.")
elif all_passed:
    print("RESULT: PARTIAL PASS — shared columns match, but some old columns are missing.")
else:
    print("RESULT: FAIL — at least one shared column differs.")

print("=" * 65)