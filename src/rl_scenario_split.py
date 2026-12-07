"""Load and validate the pretraining scenario-level RL data split."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PARTITIONS = ("development", "train", "validation", "test")


def load_scenario_split(path: Path) -> dict[str, Any]:
    """Load a Stage 4.18 split and reject overlap, omissions, or invalid IDs."""
    split = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(split, dict):
        raise ValueError("Scenario split must be a JSON object")
    if split.get("schema_version") != 1:
        raise ValueError("Unsupported scenario split schema_version")
    if split.get("dataset") != "stage_418_synthetic_forecasts":
        raise ValueError("Unexpected dataset identifier")
    if split.get("split_unit") != "scenario_id":
        raise ValueError("Scenarios must be split by scenario_id")

    scenario_range = split.get("scenario_id_range")
    if (
        not isinstance(scenario_range, list)
        or len(scenario_range) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in scenario_range)
        or scenario_range[0] < 1
        or scenario_range[1] < scenario_range[0]
    ):
        raise ValueError("scenario_id_range must contain two valid inclusive bounds")
    if isinstance(split.get("split_seed"), bool) or not isinstance(split.get("split_seed"), int):
        raise ValueError("split_seed must be an integer")

    seen: set[int] = set()
    for partition in PARTITIONS:
        values = split.get(partition)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{partition} must be a non-empty list")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError(f"{partition} must contain integer scenario IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"{partition} contains duplicate scenario IDs")
        overlap = seen.intersection(values)
        if overlap:
            raise ValueError(f"Scenario IDs occur in multiple partitions: {sorted(overlap)}")
        seen.update(values)

    expected = set(range(scenario_range[0], scenario_range[1] + 1))
    if seen != expected:
        raise ValueError(
            f"Scenario split must cover {sorted(expected)} exactly; "
            f"missing={sorted(expected - seen)}, unexpected={sorted(seen - expected)}"
        )
    if split["development"] != [1]:
        raise ValueError("Scenario 01 must remain isolated in development")
    if split.get("forecast_conditions_per_scenario") != [
        "perfect", "moderate", "severe"
    ]:
        raise ValueError("All three Stage 4.18 forecast conditions must be grouped")
    return split
