# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, Protocol, TypeVar

_MoveT = TypeVar("_MoveT", contravariant=True)
_SolutionT = TypeVar("_SolutionT", contravariant=True)
_ScoredSolutionT = TypeVar("_ScoredSolutionT", contravariant=True)
_NeighbourhoodSolutionT = TypeVar("_NeighbourhoodSolutionT", contravariant=True)
_NeighbourhoodMoveT_co = TypeVar("_NeighbourhoodMoveT_co", covariant=True)


class _MoveWithLowerBound(Protocol[_ScoredSolutionT]):
    def lower_bound_increment(self, solution: _ScoredSolutionT, /) -> int | float | None: ...


MoveScorer = Callable[[_MoveT, _SolutionT], float | None]


_MoveType = TypeVar("_MoveType", bound=_MoveWithLowerBound[Any])


class _Neighbourhood(Protocol[_NeighbourhoodSolutionT, _NeighbourhoodMoveT_co]):
    def moves(self, solution: _NeighbourhoodSolutionT, /) -> Iterable[_NeighbourhoodMoveT_co]: ...


def scored_moves(
    neighbourhood: _Neighbourhood[_ScoredSolutionT, _MoveType],
    solution: _ScoredSolutionT,
    scorer: MoveScorer[_MoveType, _ScoredSolutionT] | None,
) -> Iterable[tuple[_MoveType, float]]:
    """Yield moves with defined lower-bound increments, then apply the optional ranking scorer.

    A custom scorer changes only move ranking. The pre-existing construction
    eligibility rule is retained: moves with undefined lower-bound increments
    are not offered to the constructive algorithm.
    """
    for move in neighbourhood.moves(solution):
        lower_bound_increment = move.lower_bound_increment(solution)
        if lower_bound_increment is None:
            continue

        score = lower_bound_increment if scorer is None else scorer(move, solution)
        if score is None:
            continue
        numeric_score = float(score)
        if not math.isfinite(numeric_score):
            raise ValueError(f"Move scorer returned a non-finite score: {numeric_score}")
        yield move, numeric_score
