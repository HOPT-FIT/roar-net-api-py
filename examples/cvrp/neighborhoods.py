from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, final

from solution import Solution

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsLowerBoundIncrement,
    SupportsMoves,
)

if TYPE_CHECKING:
    from problem import Problem


@final
class AddMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    """Construction: add customer j to the current (last) route, or a new route."""

    def __init__(self, neighbourhood: AddNeighbourhood, j: int):
        self.neighbourhood = neighbourhood
        self.j = j

    def apply_move(self, solution: Solution) -> Solution:
        prob = solution.problem
        n = prob.n
        j = self.j
        load = solution.loads[-1]
        route = solution.routes[-1]
        i = route[-1] if route else 0  # depot if route empty

        if load + prob.demand[j] <= prob.capacity:
            solution.lb += prob.dist[i * n + j] + prob.dist[j * n] - prob.dist[i * n]
            solution.routes[-1].append(j)
            solution.loads[-1] += prob.demand[j]
        else:
            solution.lb += 2 * prob.dist[j]
            solution.routes.append([j])
            solution.loads.append(prob.demand[j])

        solution.not_visited.remove(j)
        return solution

    def lower_bound_increment(self, solution: Solution) -> float:
        prob = solution.problem
        n = prob.n
        j = self.j
        load = solution.loads[-1]
        route = solution.routes[-1]
        i = route[-1] if route else 0

        if load + prob.demand[j] <= prob.capacity:
            return prob.dist[i * n + j] + prob.dist[j * n] - prob.dist[i * n]
        return 2.0 * prob.dist[j]


@final
class AddNeighbourhood(SupportsMoves[Solution, AddMove]):
    def __init__(self, problem: Problem):
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[AddMove]:
        for j in sorted(solution.not_visited):
            yield AddMove(self, j)


@final
class InsertionMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    """Construction: insert customer j into an already existing route k at position i (without violating capacity), or open a new route."""

    def __init__(
        self, neighbourhood: InsertionNeighbourhood, inserted_customer: int, route: int, insertion_position: int
    ):
        self.neighbourhood = neighbourhood
        self.inserted_customer = inserted_customer
        self.route = route
        self.insertion_position = insertion_position

    def apply_move(self, solution: Solution) -> Solution:
        lbi = self.lower_bound_increment(solution)
        assert lbi is not None, "Lower bound increment should not be None for a valid insertion move."
        solution.lb += lbi

        if self.route < len(solution.routes):  # insert into existing route
            solution.routes[self.route].insert(self.insertion_position, self.inserted_customer)
            solution.loads[self.route] += solution.problem.demand[self.inserted_customer]
        else:  # open a new route
            solution.routes.append([self.inserted_customer])
            solution.loads.append(solution.problem.demand[self.inserted_customer])

        solution.not_visited.remove(self.inserted_customer)

        return solution

    def lower_bound_increment(self, solution: Solution) -> float:
        if self.route < 0 or self.route > len(solution.routes):
            return None  # invalid route index
        if self.route < len(solution.routes):  # insertion into existing route
            tour_len = len(solution.routes[self.route])
            if solution.loads[self.route] + solution.problem.demand[self.inserted_customer] > solution.problem.capacity:
                return None  # capacity violation
            tour_insertion_start = (
                solution.routes[self.route][self.insertion_position - 1] if self.insertion_position > 0 else 0
            )
            tour_insertion_end = (
                solution.routes[self.route][self.insertion_position] if self.insertion_position < tour_len else 0
            )
            lbi = (
                solution.problem.get_dist(tour_insertion_start, self.inserted_customer)
                + solution.problem.get_dist(self.inserted_customer, tour_insertion_end)
                - solution.problem.get_dist(tour_insertion_start, tour_insertion_end)
            )
        else:  # opening a new route
            lbi = solution.problem.get_dist(0, self.inserted_customer) + solution.problem.get_dist(
                self.inserted_customer, 0
            )
        return lbi


@final
class InsertionNeighbourhood(SupportsMoves[Solution, InsertionMove]):
    def __init__(self, problem: Problem):
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[InsertionMove]:
        for customer in sorted(solution.not_visited):
            for route in range(len(solution.routes) + 1):
                for position in range(len(solution.routes[route]) + 1 if route < len(solution.routes) else 1):
                    yield InsertionMove(self, customer, route, position)


@final
class MergeMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    """Construction: merge two routes r1 and r2 into one route (without violating capacity)."""

    def __init__(self, neighbourhood: MergingNeighbourhood, r1: int | list[int], r2: int | list[int]):
        """r1 and r2 can be either route indices (int) or unassigned customer to merge (only one, so only one element in the list)."""
        self.neighbourhood = neighbourhood
        self.r1 = r1
        self.r2 = r2
        for r in (r1, r2):
            if isinstance(r, list) and len(r) != 1:
                raise ValueError("If r1 or r2 is a list, it must contain exactly one unassigned customer.")

    def apply_move(self, solution: Solution) -> Solution:
        lbi = self.lower_bound_increment(solution)
        assert lbi is not None, "Lower bound increment should not be None for a valid merge move."
        solution.lb += lbi

        route1 = solution.routes[self.r1] if isinstance(self.r1, int) else self.r1
        route2 = solution.routes[self.r2] if isinstance(self.r2, int) else self.r2
        merged_route = route1 + route2
        load1 = solution.loads[self.r1] if isinstance(self.r1, int) else solution.problem.demand[self.r1[0]]
        load2 = solution.loads[self.r2] if isinstance(self.r2, int) else solution.problem.demand[self.r2[0]]
        merged_load = load1 + load2

        unvisited_to_remove = [
            self.r2[0] if isinstance(self.r2, list) else None,
            self.r1[0] if isinstance(self.r1, list) else None,
        ]

        for uc in unvisited_to_remove:
            if uc is not None:
                solution.not_visited.remove(uc)

        route_ids_to_remove = [
            self.r1 if isinstance(self.r1, int) else None,
            self.r2 if isinstance(self.r2, int) else None,
        ]

        valid_route_ids_to_remove = [rid for rid in route_ids_to_remove if rid is not None]
        for route_id_to_remove in sorted(valid_route_ids_to_remove, reverse=True):
            if route_id_to_remove is not None:
                del solution.loads[route_id_to_remove]
                del solution.routes[route_id_to_remove]

        solution.routes.append(merged_route)
        solution.loads.append(merged_load)

        return solution

    def lower_bound_increment(self, solution: Solution) -> float:
        load_r1 = solution.loads[self.r1] if isinstance(self.r1, int) else solution.problem.demand[self.r1[0]]
        load_r2 = solution.loads[self.r2] if isinstance(self.r2, int) else solution.problem.demand[self.r2[0]]
        r1_route = solution.routes[self.r1] if isinstance(self.r1, int) else self.r1
        r2_route = solution.routes[self.r2] if isinstance(self.r2, int) else self.r2
        if load_r1 + load_r2 > solution.problem.capacity:
            return None  # capacity violation

        return -(
            solution.problem.get_dist(solution.problem.depot, r2_route[0])
            + solution.problem.get_dist(r1_route[-1], solution.problem.depot)
        ) + solution.problem.get_dist(r1_route[-1], r2_route[0])


@final
class MergingNeighbourhood(SupportsMoves[Solution, MergeMove]):
    def __init__(self, problem: Problem):
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[MergeMove]:
        for r1 in range(len(solution.routes)):
            for r2 in range(r1 + 1, len(solution.routes)):
                yield MergeMove(self, r1, r2)

        for uc1 in solution.not_visited:
            for uc2 in solution.not_visited:
                if uc1 != uc2:
                    yield MergeMove(self, [uc1], [uc2])

        for r1 in range(len(solution.routes)):
            for uc in solution.not_visited:
                yield MergeMove(self, r1, [uc])
                yield MergeMove(self, [uc], r1)
