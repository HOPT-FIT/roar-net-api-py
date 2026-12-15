# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..algorithms.greedy_construction import greedy_construction
from .gp_primitives import DEFAULT_PRIMITIVES, PrimitiveSpec


@dataclass(frozen=True)
class GPConfig:
    """Configuration for Genetic Programming of constructive move scorers.

    The ``primitives`` field defines the available GP operations. Extend the
    defaults with ``DEFAULT_PRIMITIVES + (my_primitive,)`` or provide a
    completely custom set. Features remain problem-provided terminals.

    ``construction_algorithm`` is a callable that accepts the ``problem``,
    ``solution``, and ``scorer`` keyword arguments. The built-in scorer-aware
    algorithms are greedy construction, random-tie-breaking greedy construction,
    and beam search; GRASP does not currently support scorers. Use
    ``functools.partial`` to bind supported algorithm parameters, such as beam
    width. The algorithm is also used by the default per-instance fitness
    function and to produce the returned target solution.

    ``instance_fitness`` can replace the default per-instance evaluation. It
    receives the candidate scorer, problem, and an optional initial solution,
    and must return a scalar to minimise. ``fitness_aggregator`` combines those
    scores across the training problems; it defaults to their arithmetic mean.
    The default instance score is ``(candidate - baseline) / max(abs(baseline), 1)``;
    an undefined objective produces positive infinity.
    """

    time_budget: float = 10.0
    population_size: int = 20
    max_tree_depth: int = 4
    tournament_size: int = 3
    crossover_probability: float = 0.7
    mutation_probability: float = 0.4
    seed: int | None = None
    training_problems: Sequence[Any] = ()
    construction_algorithm: Callable[..., Any] = greedy_construction
    instance_fitness: Callable[[Any, Any, Any | None], int | float] | None = None
    fitness_aggregator: Callable[[Sequence[float]], int | float] | None = None
    primitives: tuple[PrimitiveSpec, ...] = DEFAULT_PRIMITIVES

    def __post_init__(self) -> None:
        if self.time_budget <= 0:
            raise ValueError("time_budget must be positive")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.max_tree_depth < 1:
            raise ValueError("max_tree_depth must be at least 1")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size cannot exceed population_size")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must be between 0 and 1")
        if not 0.0 <= self.mutation_probability <= 1.0:
            raise ValueError("mutation_probability must be between 0 and 1")


__all__ = ["GPConfig"]
