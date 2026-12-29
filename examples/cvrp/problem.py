# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Self, TextIO, final

from neighborhoods import (
    InsertionNeighbourhood,
    MergingNeighbourhood,
    ParallelAddNeighbourhood,
    SequentialAddNeighbourhood,
)
from solution import Solution
from vrplib.parse import parse_vrplib

from roar_net_api.operations import (
    SupportsConstructionNeighbourhood,
    SupportsEmptySolution,
)


@final
class Problem(
    SupportsConstructionNeighbourhood[
        SequentialAddNeighbourhood | ParallelAddNeighbourhood | InsertionNeighbourhood | MergingNeighbourhood
    ],
    SupportsEmptySolution[Solution],
):
    def __init__(
        self,
        dist: tuple[int, ...],
        n: int,
        demand: list[int],
        capacity: int,
        name: str = "unnamed",
        neighbourhood: SequentialAddNeighbourhood
        | ParallelAddNeighbourhood
        | InsertionNeighbourhood
        | MergingNeighbourhood
        | None = None,
    ):
        self.dist = dist
        self.n = n
        self.demand = demand
        self.capacity = capacity
        self.name = name
        self.c_nbhood: (
            SequentialAddNeighbourhood | ParallelAddNeighbourhood | InsertionNeighbourhood | MergingNeighbourhood | None
        ) = neighbourhood
        self.depot = 0  # depot is always node 0 in our representation
        self.distance_scale = max(
            sum(self.get_dist(self.depot, customer) for customer in range(1, n)) / max(n - 1, 1),
            1.0,
        )

    def construction_neighbourhood(
        self,
    ) -> SequentialAddNeighbourhood | ParallelAddNeighbourhood | InsertionNeighbourhood | MergingNeighbourhood:
        if self.c_nbhood is None:
            self.c_nbhood = MergingNeighbourhood(self)
        return self.c_nbhood

    def empty_solution(self) -> Solution:
        if isinstance(self.construction_neighbourhood(), MergingNeighbourhood):
            return Solution(
                self,
                [[c] for c in range(1, self.n)],
                [self.demand[c] for c in range(1, self.n)],
                set(),
                sum(2 * self.get_dist(self.depot, c) for c in range(1, self.n)),
            )
        else:
            # One empty route, with no load, all customers unvisited, lower bound 0
            return Solution(self, [[]], [0], set(range(1, self.n)), 0)

    @classmethod
    def from_textio(
        cls,
        f: TextIO,
        neighbourhood: SequentialAddNeighbourhood
        | ParallelAddNeighbourhood
        | InsertionNeighbourhood
        | MergingNeighbourhood
        | None = None,
    ) -> Self:
        data = parse_vrplib(f.read(), compute_edge_weights=True)

        problem_type = str(data.get("type", "")).upper()
        if problem_type != "CVRP":
            raise ValueError(f"Expected a CVRP instance, got TYPE={problem_type!r}")

        try:
            n = int(data["dimension"])
            capacity = int(data["capacity"])
            demands = [int(value) for value in data["demand"]]  # type: ignore[index]
            edge_matrix = data["edge_weight"].tolist()  # type: ignore[index]
            depots = [int(value) for value in data["depot"]]  # type: ignore[index]
        except KeyError as error:
            raise ValueError(f"Missing required VRPLIB field: {error.args[0]}") from error
        except AttributeError as error:
            raise ValueError("VRPLIB edge weights must be a matrix") from error

        if len(demands) != n:
            raise ValueError(f"Expected {n} demand values, got {len(demands)}")
        if len(edge_matrix) != n or any(len(row) != n for row in edge_matrix):
            raise ValueError(f"Expected an {n}x{n} edge-weight matrix")
        if len(depots) != 1:
            raise ValueError(f"Expected exactly one depot, got {len(depots)}")

        depot = depots[0]
        if not 0 <= depot < n:
            raise ValueError(f"Depot index {depot} is outside the instance")

        # Problem uses node 0 as the depot; vrplib normalizes depot IDs to zero
        # based indices but does not necessarily place it first in every input.
        order = [depot, *[index for index in range(n) if index != depot]]
        demand = [demands[index] for index in order]
        dist = tuple(int(edge_matrix[i][j] + 0.5) for i in order for j in order)

        name = str(data.get("name", "unnamed"))
        return cls(dist, n, demand, capacity, name, neighbourhood)

    def get_dist(self, i: int, j: int) -> int:
        """Get the distance between customer i and customer j."""
        if not (0 <= i < self.n) or not (0 <= j < self.n):
            raise ValueError(f"Customer indices must be in range [0, {self.n}), got {i}, {j}")
        return self.dist[i * self.n + j]
