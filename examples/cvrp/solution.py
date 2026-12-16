# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING, Self, TextIO, final

from roar_net_api.operations import (
    SupportsCopySolution,
    SupportsLowerBound,
    SupportsObjectiveValue,
)

if TYPE_CHECKING:
    from .problem import Problem


@final
class Solution(SupportsCopySolution, SupportsObjectiveValue, SupportsLowerBound):
    def __init__(
        self,
        problem: Problem,
        routes: list[list[int]],
        loads: list[int],
        not_visited: set[int],
        lb: int,
    ):
        self.problem = problem
        self.routes = routes  # list of routes, each a list of customer indices
        self.loads = loads  # load of each route
        self.not_visited = not_visited
        self.lb = lb

    def __str__(self) -> str:
        return " | ".join(" ".join(map(str, r)) for r in self.routes)

    @property
    def is_feasible(self) -> bool:
        return len(self.not_visited) == 0 and all(l <= self.problem.capacity for l in self.loads)

    def to_textio(self, f: TextIO) -> None:
        for i, route in enumerate(self.routes):
            f.write("Route #%d:" % (i + 1))
            f.writelines(" %d" % (c + 1) for c in route)
            f.write("\n")
        f.write("Cost %d\n" % self.lb)

    def copy_solution(self) -> Self:
        # share the (immutable) problem; deep-copy the mutable parts
        return self.__class__(
            self.problem,
            [list(r) for r in self.routes],
            list(self.loads),
            set(self.not_visited),
            self.lb,
        )

    def objective_value(self) -> int | None:
        return self.lb if self.is_feasible else None

    def lower_bound(self) -> int:
        return self.lb
