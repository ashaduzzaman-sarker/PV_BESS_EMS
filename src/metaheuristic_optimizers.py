"""Feasibility-first genetic and particle-swarm schedule optimizers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from battery_environment import (
    BatteryEnvironment,
    BatterySystemConfig,
    InfeasibleOperatingPoint,
)


@dataclass(frozen=True)
class ScheduleEvaluation:
    fitness: tuple[float, ...]
    actions_kw: tuple[float, ...]
    operating_cost: float
    terminal_soc_pct: Optional[float]
    terminal_deviation_pp: Optional[float]
    feasible: bool
    completed_steps: int
    failure_reason: Optional[str] = None


class ScheduleEvaluator:
    """Reuse one validated environment while ranking many candidate schedules."""

    def __init__(self, data: pd.DataFrame, config: BatterySystemConfig) -> None:
        self.data = data
        self.config = config
        self.env = BatteryEnvironment(
            data,
            config=config,
            forecast_horizon=1,
            terminal_soc_penalty_per_kwh=0.0,
        )

    def evaluate(self, decision_actions_kw: np.ndarray) -> ScheduleEvaluation:
        """Evaluate T-1 actions and repair the last action to the hard target."""
        actions = np.asarray(decision_actions_kw, dtype=float)
        expected_size = len(self.data) - 1
        if actions.ndim != 1 or len(actions) != expected_size:
            raise ValueError(f"Expected {expected_size} decision actions")
        if not np.isfinite(actions).all():
            raise ValueError("Decision actions must be finite")

        self.env.reset()
        operating_cost = 0.0
        completed_steps = 0
        for action in actions:
            try:
                _, _, _, _, info = self.env.step(float(action))
            except InfeasibleOperatingPoint as exc:
                return ScheduleEvaluation(
                    fitness=(2.0, -float(completed_steps), operating_cost),
                    actions_kw=tuple(float(value) for value in actions),
                    operating_cost=operating_cost,
                    terminal_soc_pct=None,
                    terminal_deviation_pp=None,
                    feasible=False,
                    completed_steps=completed_steps,
                    failure_reason=str(exc),
                )
            operating_cost += float(info["operating_cost"])
            completed_steps += 1

        target_energy = self.config.terminal_soc * self.config.battery_capacity_kwh
        energy_delta = target_energy - self.env.energy_kwh
        if abs(energy_delta) <= 1e-12:
            terminal_action = 0.0
        elif energy_delta > 0:
            terminal_action = energy_delta / (
                self.config.charge_efficiency * self.config.time_step_hours
            )
        else:
            terminal_action = energy_delta * self.config.discharge_efficiency / (
                self.config.time_step_hours
            )

        try:
            _, _, _, _, terminal_info = self.env.step(float(terminal_action))
        except InfeasibleOperatingPoint as exc:
            return ScheduleEvaluation(
                fitness=(2.0, -float(completed_steps), operating_cost),
                actions_kw=tuple(float(value) for value in actions) + (terminal_action,),
                operating_cost=operating_cost,
                terminal_soc_pct=None,
                terminal_deviation_pp=None,
                feasible=False,
                completed_steps=completed_steps,
                failure_reason=str(exc),
            )

        operating_cost += float(terminal_info["operating_cost"])
        terminal_soc_pct = float(terminal_info["soc_end_pct"])
        terminal_deviation_pp = abs(
            terminal_soc_pct - 100.0 * self.config.terminal_soc
        )
        target_met = bool(terminal_info["terminal_soc_met"])
        fitness = (
            (0.0, operating_cost)
            if target_met
            else (1.0, terminal_deviation_pp, operating_cost)
        )
        return ScheduleEvaluation(
            fitness=fitness,
            actions_kw=tuple(float(value) for value in actions) + (terminal_action,),
            operating_cost=operating_cost,
            terminal_soc_pct=terminal_soc_pct,
            terminal_deviation_pp=terminal_deviation_pp,
            feasible=target_met,
            completed_steps=len(self.data),
            failure_reason=None if target_met else "Terminal SOC target not met",
        )


def evaluate_schedule(
    decision_actions_kw: np.ndarray,
    data: pd.DataFrame,
    config: BatterySystemConfig,
) -> ScheduleEvaluation:
    """Evaluate a single candidate schedule using the physical environment."""
    return ScheduleEvaluator(data, config).evaluate(decision_actions_kw)


def _validate_search_settings(population_size: int, iterations: int) -> None:
    if isinstance(population_size, bool) or population_size < 4:
        raise ValueError("population_size must be an integer >= 4")
    if int(population_size) != population_size:
        raise ValueError("population_size must be an integer >= 4")
    if isinstance(iterations, bool) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if int(iterations) != iterations:
        raise ValueError("iterations must be a positive integer")


def _history_row(iteration: int, evaluation: ScheduleEvaluation) -> dict[str, float]:
    return {
        "iteration": float(iteration),
        "best_feasible_cost": (
            evaluation.operating_cost if evaluation.feasible else float("nan")
        ),
        "best_terminal_deviation_pp": (
            evaluation.terminal_deviation_pp
            if evaluation.terminal_deviation_pp is not None
            else float("nan")
        ),
        "feasible": float(evaluation.feasible),
    }


def genetic_search(
    data: pd.DataFrame,
    config: BatterySystemConfig,
    seed: int,
    population_size: int = 24,
    generations: int = 40,
) -> tuple[ScheduleEvaluation, list[dict[str, float]], int]:
    """Minimize the dispatch cost with a bounded real-coded genetic algorithm."""
    _validate_search_settings(population_size, generations)
    dimension = len(data) - 1
    if dimension < 1:
        raise ValueError("At least two intervals are required for optimization")

    evaluator = ScheduleEvaluator(data, config)
    rng = np.random.default_rng(seed)
    lower, upper = -config.max_discharge_kw, config.max_charge_kw
    span = upper - lower
    population = rng.uniform(lower, upper, size=(population_size, dimension))
    population[0] = 0.0
    elite_count = max(1, population_size // 12)
    mutation_probability = max(1.0 / dimension, 0.04)
    best: Optional[ScheduleEvaluation] = None
    history: list[dict[str, float]] = []
    evaluation_count = 0

    for generation in range(generations + 1):
        evaluations = [
            evaluator.evaluate(individual)
            for individual in population
        ]
        evaluation_count += len(evaluations)
        ranked = sorted(range(population_size), key=lambda index: evaluations[index].fitness)
        generation_best = evaluations[ranked[0]]
        if best is None or generation_best.fitness < best.fitness:
            best = generation_best
        history.append(_history_row(generation, best))
        if generation == generations:
            break

        next_population = [
            population[index].copy() for index in ranked[:elite_count]
        ]
        mutation_scale = span * (
            0.25 * (1.0 - generation / generations) + 0.02
        )
        while len(next_population) < population_size:
            parent_a = _tournament_select(population, evaluations, rng)
            parent_b = _tournament_select(population, evaluations, rng)
            blend = rng.random(dimension)
            child = blend * parent_a + (1.0 - blend) * parent_b
            mutation_mask = rng.random(dimension) < mutation_probability
            child += (
                rng.normal(0.0, mutation_scale, size=dimension)
                * mutation_mask
            )
            next_population.append(np.clip(child, lower, upper))
        population = np.asarray(next_population)

    if best is None:
        raise RuntimeError("Genetic search produced no candidate evaluations")
    return best, history, evaluation_count


def _tournament_select(
    population: np.ndarray,
    evaluations: list[ScheduleEvaluation],
    rng: np.random.Generator,
) -> np.ndarray:
    candidates = rng.integers(0, len(population), size=min(3, len(population)))
    winner = min(candidates, key=lambda index: evaluations[int(index)].fitness)
    return population[int(winner)]


def particle_swarm_search(
    data: pd.DataFrame,
    config: BatterySystemConfig,
    seed: int,
    population_size: int = 24,
    iterations: int = 40,
) -> tuple[ScheduleEvaluation, list[dict[str, float]], int]:
    """Minimize dispatch cost with bounded continuous particle-swarm search."""
    _validate_search_settings(population_size, iterations)
    dimension = len(data) - 1
    if dimension < 1:
        raise ValueError("At least two intervals are required for optimization")

    evaluator = ScheduleEvaluator(data, config)
    rng = np.random.default_rng(seed)
    lower, upper = -config.max_discharge_kw, config.max_charge_kw
    span = upper - lower
    positions = rng.uniform(lower, upper, size=(population_size, dimension))
    positions[0] = 0.0
    velocity_limit = span * 0.20
    velocities = rng.uniform(
        -velocity_limit * 0.5,
        velocity_limit * 0.5,
        size=(population_size, dimension),
    )
    personal_positions = positions.copy()
    personal_evaluations: list[Optional[ScheduleEvaluation]] = [
        None
    ] * population_size
    global_position: Optional[np.ndarray] = None
    global_evaluation: Optional[ScheduleEvaluation] = None
    history: list[dict[str, float]] = []
    evaluation_count = 0

    inertia = 0.729
    cognitive = 1.49445
    social = 1.49445
    for iteration in range(iterations + 1):
        current_evaluations = [
            evaluator.evaluate(position)
            for position in positions
        ]
        evaluation_count += len(current_evaluations)

        for index, current in enumerate(current_evaluations):
            previous = personal_evaluations[index]
            if previous is None or current.fitness < previous.fitness:
                personal_positions[index] = positions[index].copy()
                personal_evaluations[index] = current
            if global_evaluation is None or current.fitness < global_evaluation.fitness:
                global_position = positions[index].copy()
                global_evaluation = current

        if global_evaluation is None:
            raise RuntimeError("Particle swarm produced no candidate evaluations")
        history.append(_history_row(iteration, global_evaluation))
        if iteration == iterations:
            break

        if global_position is None:
            raise RuntimeError("Particle swarm has no global-best position")
        r_personal = rng.random((population_size, dimension))
        r_global = rng.random((population_size, dimension))
        velocities = (
            inertia * velocities
            + cognitive * r_personal * (personal_positions - positions)
            + social * r_global * (global_position - positions)
        )
        velocities = np.clip(velocities, -velocity_limit, velocity_limit)
        positions = np.clip(positions + velocities, lower, upper)

    if global_evaluation is None:
        raise RuntimeError("Particle swarm produced no candidate evaluations")
    return global_evaluation, history, evaluation_count
