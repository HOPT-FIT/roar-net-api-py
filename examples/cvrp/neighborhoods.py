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
class MergeMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    """Construction: merge two routes r1 and r2 into one route (without violating capacity)."""

    def __init__(self, neighbourhood: MergingNeighbourhood, r1: int, r2: int):
        self.neighbourhood = neighbourhood
        self.r1 = r1
        self.r2 = r2

    def apply_move(self, solution: Solution) -> Solution:
        # TODO
        pass

    def lower_bound_increment(self, solution: Solution) -> float:
        # TODO
        pass


# ------------------------------- Neighbourhoods ------------------------------


@final
class AddNeighbourhood(SupportsMoves[Solution, AddMove]):
    def __init__(self, problem: Problem):
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[AddMove]:
        for j in sorted(solution.not_visited):
            yield AddMove(self, j)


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
class MergingNeighbourhood(SupportsMoves[Solution, MergeMove]):
    def __init__(self, problem: Problem):
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[MergeMove]:
        pass
