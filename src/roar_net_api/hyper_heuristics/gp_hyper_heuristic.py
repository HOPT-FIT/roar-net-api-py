# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger
from statistics import fmean
from time import perf_counter
from typing import Any, Generic, Protocol, TypeVar

from geneticengine.algorithms.gp.gp import GeneticProgramming
from geneticengine.algorithms.gp.operators.combinators import ParallelStep, SequenceStep
from geneticengine.algorithms.gp.operators.crossover import GenericCrossoverStep
from geneticengine.algorithms.gp.operators.elitism import ElitismStep
from geneticengine.algorithms.gp.operators.mutation import GenericMutationStep
from geneticengine.algorithms.gp.operators.novelty import NoveltyStep
from geneticengine.algorithms.gp.operators.selection import TournamentSelection
from geneticengine.evaluation.budget import TimeBudget
from geneticengine.evaluation.tracker import ProgressTracker
from geneticengine.problems import SingleObjectiveProblem
from geneticengine.random.sources import NativeRandomSource
from geneticengine.representations.tree.initializations import MaxDepthDecider
from geneticengine.representations.tree.treebased import TreeBasedRepresentation

from ..operations import (
    FeatureValueType,
    SupportsCopySolution,
    SupportsDescription,
    SupportsFeatureName,
    SupportsFeatureValue,
    SupportsFeatureValueType,
    SupportsObjectiveValue,
)
from .gp_config import GPConfig
from .gp_primitives import Constant, GPGrammar, NumExpr, build_gp_grammar

log = getLogger(__name__)


class _Solution(SupportsObjectiveValue, SupportsCopySolution, Protocol): ...


_TSolution = TypeVar("_TSolution", bound=_Solution)
_TSolution_co = TypeVar("_TSolution_co", bound=_Solution, covariant=True)


class _Problem(Protocol[_TSolution_co]):
    def empty_solution(self) -> _TSolution_co: ...

    def construction_neighbourhood(self) -> Any: ...


class GPScorer(
    SupportsFeatureValue[Any, Any],
    SupportsFeatureName,
    SupportsFeatureValueType,
    SupportsDescription,
):
    """Callable wrapper around an evolved numerical GP expression."""

    def __init__(self, expression: NumExpr):
        self.expression = expression

    def __call__(self, move: Any, solution: Any) -> float | None:
        value = self.expression.evaluate(move, solution)
        if value is None:
            return None
        if not math.isfinite(value):
            return 1e12
        return value

    def feature_value(self, move: Any, solution: Any) -> float | None:
        return self(move, solution)

    def feature_name(self) -> str:
        return "gp_scorer"

    def feature_value_type(self) -> FeatureValueType:
        return FeatureValueType.FLOAT

    def description(self) -> str:
        return f"Genetic Programming move-scoring expression: {self.expression.render()}"

    def __str__(self) -> str:
        return self.expression.render()


@dataclass(frozen=True)
class GPResult(Generic[_TSolution]):
    """Evolved scorer, aggregate training fitness, and target solution.

    `fitness` is the aggregate score used to select the scorer during training.
    `objective_value` is the raw objective value of `solution` on the target
    problem.
    """

    scorer: GPScorer
    solution: _TSolution
    fitness: float
    objective_value: int | float | None


@dataclass
class GPStats:
    """Optional progress statistics reported by GeneticEngine."""

    fitness_evaluations: int = 0


def _relative_improvement(objective: float | None, baseline: float | None) -> float:
    if objective is None:
        return float("inf")
    if baseline is None:
        return float("inf")
    scale = max(abs(float(baseline)), 1.0)
    return (float(objective) - float(baseline)) / scale


def _mean_fitness(scores: Sequence[float]) -> float:
    return fmean(scores)


def _validate_training_features(
    target_features: Sequence[Any],
    training_problems: Sequence[Any],
) -> None:
    expected = tuple((feature.feature_name(), feature.feature_value_type()) for feature in target_features)
    for training_problem in training_problems:
        features = training_problem.construction_neighbourhood().features()
        actual = tuple((feature.feature_name(), feature.feature_value_type()) for feature in features)
        if actual != expected:
            raise ValueError(
                "Training problems must expose the same ordered feature names and value types as the target problem."
            )


def evolve_gp_scorer(
    problem: _Problem[_TSolution],
    config: GPConfig | None = None,
    solution: _TSolution | None = None,
    extra_features: Sequence[Any] = (),
    stats: GPStats | None = None,
) -> GPResult[_TSolution]:
    """Evolve a typed GP move scorer using configurable per-instance fitness and aggregation.

    `Feature` instances used by this operation must be reusable across all training instances: they
    should derive values from the supplied move and solution, rather than capture one problem instance.
    Training problems must expose matching, ordered feature names and value types.

    By default, each instance is scored by the relative improvement of the configured construction
    algorithm over its unscored baseline. The default fitness aggregator takes the arithmetic mean.
    A custom instance fitness can evaluate the scorer with any algorithms or metric; a custom
    aggregator combines those per-instance values.

    If ``stats`` is provided, ``fitness_evaluations`` is populated from GeneticEngine's
    ``ProgressTracker``. It counts evaluated GP individuals, including the initial population, but
    does not include feature-only scorers evaluated before the GP search.
    """
    started = perf_counter()
    if stats is not None:
        stats.fitness_evaluations = 0

    cfg = GPConfig() if config is None else config
    algorithm = cfg.construction_algorithm
    target_neighbourhood = problem.construction_neighbourhood()
    problem_features = tuple(target_neighbourhood.features())
    target_features = problem_features + tuple(extra_features)
    if not target_features:
        raise ValueError("The construction neighbourhood must provide at least one numeric Feature.")

    training_problems = cfg.training_problems or (problem,)
    _validate_training_features(problem_features, training_problems)

    grammar_spec: GPGrammar = build_gp_grammar(target_features, cfg.primitives)

    baseline_values: dict[int, int | float | None] = {}

    def default_instance_fitness(
        scorer: GPScorer,
        training_problem: Any,
        initial_solution: Any | None,
    ) -> float:
        problem_id = id(training_problem)
        if problem_id not in baseline_values:
            baseline_start = initial_solution.copy_solution() if initial_solution is not None else None
            baseline_solution = algorithm(
                problem=training_problem,
                solution=baseline_start,
                scorer=None,
            )
            baseline_values[problem_id] = baseline_solution.objective_value()

        candidate_start = initial_solution.copy_solution() if initial_solution is not None else None
        candidate_solution = algorithm(
            problem=training_problem,
            solution=candidate_start,
            scorer=scorer,
        )
        return _relative_improvement(candidate_solution.objective_value(), baseline_values[problem_id])

    instance_fitness = default_instance_fitness if cfg.instance_fitness is None else cfg.instance_fitness
    fitness_aggregator = _mean_fitness if cfg.fitness_aggregator is None else cfg.fitness_aggregator

    initial_expression = (
        grammar_spec.numeric_feature_terminals[0]() if grammar_spec.numeric_feature_terminals else Constant(0.0)
    )
    best_scorer = GPScorer(initial_expression)
    best_fitness = float("inf")

    def evaluate(expression: NumExpr) -> float:
        nonlocal best_scorer, best_fitness
        scorer = GPScorer(expression)
        scores: list[float] = []
        for training_problem in training_problems:
            initial = solution if training_problem is problem else None
            score = float(
                instance_fitness(
                    scorer,
                    training_problem,
                    initial.copy_solution() if initial is not None else None,
                )
            )
            if math.isnan(score):
                raise ValueError("instance_fitness must not return NaN")
            scores.append(score)
        fitness = float(fitness_aggregator(scores))
        if math.isnan(fitness):
            raise ValueError("fitness_aggregator must not return NaN")
        if fitness < best_fitness:
            best_fitness = fitness
            best_scorer = scorer
            log.info("GP best training fitness %.6f: %s", fitness, best_scorer)
        return fitness

    # Evaluate simple feature-only rules before spending time on the population search.
    for terminal_type in grammar_spec.numeric_feature_terminals:
        if perf_counter() - started >= cfg.time_budget:
            break
        evaluate(terminal_type())

    rng = NativeRandomSource(cfg.seed)
    representation = TreeBasedRepresentation(
        grammar=grammar_spec.grammar,
        decider=MaxDepthDecider(rng, grammar_spec.grammar, max_depth=cfg.max_tree_depth),
    )
    gp_problem = SingleObjectiveProblem(fitness_function=evaluate, minimize=True)
    gp_step = ParallelStep(
        [
            ElitismStep(),
            NoveltyStep(),
            SequenceStep(
                TournamentSelection(cfg.tournament_size),
                GenericCrossoverStep(cfg.crossover_probability),
                GenericMutationStep(cfg.mutation_probability),
            ),
        ],
        weights=[10, 10, 80],
    )

    remaining_budget = cfg.time_budget - (perf_counter() - started)
    if remaining_budget > 0:
        tracker = ProgressTracker(gp_problem) if stats is not None else None
        GeneticProgramming(
            problem=gp_problem,
            budget=TimeBudget(remaining_budget),
            representation=representation,
            random=rng,
            tracker=tracker,
            population_size=cfg.population_size,
            step=gp_step,
        ).search()
        if stats is not None and tracker is not None:
            stats.fitness_evaluations = tracker.get_number_evaluations()

    final_solution = algorithm(
        problem=problem,
        solution=solution.copy_solution() if solution is not None else None,
        scorer=best_scorer,
    )
    target_objective = final_solution.objective_value()

    log.info("GP search elapsed %.3fs", perf_counter() - started)
    return GPResult(best_scorer, final_solution, best_fitness, target_objective)


def gp_hyper_heuristic(
    problem: _Problem[_TSolution],
    config: GPConfig | None = None,
    solution: _TSolution | None = None,
    stats: GPStats | None = None,
) -> _TSolution:
    """Solve a problem using Genetic Programming to design a constructive move scorer."""
    return evolve_gp_scorer(problem, config=config, solution=solution, stats=stats).solution


__all__ = ["GPResult", "GPScorer", "GPStats", "evolve_gp_scorer", "gp_hyper_heuristic"]
