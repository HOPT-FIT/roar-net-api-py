from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, final

from roar_net_api.operations import (
    FeatureValueType,
    SupportsFeatureName,
    SupportsFeatureValue,
    SupportsFeatureValueType,
)

if TYPE_CHECKING:
    from problem import Problem


@final
class CvrpFeature(
    SupportsFeatureValue[Any, Any],
    SupportsFeatureName,
    SupportsFeatureValueType,
):
    """A named, typed move feature used by a CVRP construction neighbourhoods."""

    def __init__(
        self,
        name: str,
        description: str,
        value_type: FeatureValueType,
        evaluator: Callable[[Any, Any], int | float | bool | None],
    ):
        self._name = name
        self._value_type = value_type
        self._evaluator = evaluator
        self._description = description

    def feature_name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description

    def feature_value_type(self) -> FeatureValueType:
        return self._value_type

    def feature_value(self, move: Any, solution: Any) -> int | float | bool | None:
        return self._evaluator(move, solution)


def edge_cost_delta(
    problem: Problem,
    removed_edges: tuple[tuple[int, int], ...],
    added_edges: tuple[tuple[int, int], ...],
) -> int:
    """Return the cost change from replacing directed route edges."""
    removed_cost = sum(problem.get_dist(start, end) for start, end in removed_edges)
    added_cost = sum(problem.get_dist(start, end) for start, end in added_edges)
    return added_cost - removed_cost


def normalized_distance(problem: Problem, distance: float) -> float:
    """Scale a distance by the instance's typical depot-to-customer distance."""
    return float(distance) / float(problem.distance_scale)


def normalized_ratio(value: float, denominator: float) -> float:
    """Return a stable ratio, using zero when the denominator is zero."""
    return float(value) / denominator if denominator else 0.0
