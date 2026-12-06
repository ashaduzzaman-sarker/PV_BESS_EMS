
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FORECAST_DIR = (
    PROJECT_ROOT / "data" / "forecasts" / "stage_414"
)

sys.path.insert(0, str(SRC_DIR))

from ems_optimizer import PARAMS
from mpc_optimizer import run_mpc_ems


FAILED_CASES = [
    ("severe_seed202_night_fp", 3),
    ("severe_seed202_standard", 3),
    ("severe_seed303_night_fp", 3),
    ("severe_seed303_standard", 3),
    ("severe_seed101_night_fp", 12),
    ("severe_seed101_standard", 12),
    ("severe_seed404_night_fp", 12),
    ("severe_seed404_standard", 12),
]

TERMINAL_PENALTY = 0.05


def main():
    print("=" * 75)
    print("STAGE 4.14C.1 — MPC INFEASIBILITY DIAGNOSTICS")
    print("=" * 75)

    print(f"Cases to investigate: {len(FAILED_CASES)}")
    print(f"Terminal penalty: ${TERMINAL_PENALTY:.2f}/kWh")

    for index, (case, horizon) in enumerate(
        FAILED_CASES, start=1
    ):
        file_path = FORECAST_DIR / f"forecast_{case}.csv"

        print("\n" + "-" * 75)
        print(f"[{index}/{len(FAILED_CASES)}] {case}")
        print(f"Prediction horizon: {horizon} hours")

        if not file_path.exists():
            print(f"ERROR: Forecast file not found: {file_path}")
            continue

        df = pd.read_csv(file_path)

        try:
            results, summary = run_mpc_ems(
                df,
                PARAMS,
                horizon=horizon,
                terminal_penalty=TERMINAL_PENALTY,
                diagnostic_label=case,
            )

            print("This case completed successfully during diagnostic replay.")

        except RuntimeError as exc:
            print(f"Expected solver failure reproduced: {exc}")

        except Exception as exc:
            print(f"Unexpected diagnostic error: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 75)
    print("DIAGNOSTIC REPLAY COMPLETED")
    print("=" * 75)

    print(
        "Inspect the files in:\n"
        "results/mpc_infeasibility_diagnostics/"
    )


if __name__ == "__main__":
    main()
