from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, final

from features import CvrpFeature, edge_cost_delta
from solution import Solution

from roar_net_api.operations import (
    FeatureValueType,
    SupportsApplyMove,
    SupportsFeatures,
    SupportsLowerBoundIncrement,
    SupportsMoves,
)

if TYPE_CHECKING:
    from problem import Problem


@final
class InsertionMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    """Insert customer inserted_customer into route r at position i (without violating capacity), if route r does not exist yet, open a new route.
    Route and position indexes are zero-based and can exceed the existing indexes only by one at most, to indicate
    opening a new route or inserting at the end of an existing route respectively. Meaning only r such that (r >= 0 and r <= len(routes)) and
    i such that(i >= 0 and i <= len(routes[r])) are valid."""

    def __init__(self, neighbourhood: InsertionNeighbourhood, inserted_customer: int, r: int, i: int):
        self.neighbourhood = neighbourhood
        self.inserted_customer = inserted_customer
        self.r = r
        self.i = i

    def apply_move(self, solution: Solution) -> Solution:
        lbi = self.lower_bound_increment(solution)
        assert lbi is not None, "Lower bound increment should not be None for applicable move."
        solution.lb += lbi

        if self.r < len(solution.routes):  # insert into existing route
            solution.routes[self.r].insert(self.i, self.inserted_customer)
            solution.loads[self.r] += solution.problem.demand[self.inserted_customer]
        else:  # open a new route
            solution.routes.append([self.inserted_customer])
            solution.loads.append(solution.problem.demand[self.inserted_customer])

        solution.not_visited.remove(self.inserted_customer)

        return solution

    def lower_bound_increment(self, solution: Solution) -> int | None:
        if (
            self.r < 0
            or self.r > len(solution.routes)
            or self.i < 0
            or self.i > (len(solution.routes[self.r]) if self.r < len(solution.routes) else 0)
        ):
            return None  # invalid route index or insertion position
        if self.r < len(solution.routes):  # insertion into existing route
            tour_len = len(solution.routes[self.r])
            if solution.loads[self.r] + solution.problem.demand[self.inserted_customer] > solution.problem.capacity:
                return None  # capacity violation
            tour_insertion_start = solution.routes[self.r][self.i - 1] if self.i > 0 else 0
            tour_insertion_end = solution.routes[self.r][self.i] if self.i < tour_len else 0
            return edge_cost_delta(
                solution.problem,
                ((tour_insertion_start, tour_insertion_end),),
                (
                    (tour_insertion_start, self.inserted_customer),
                    (self.inserted_customer, tour_insertion_end),
                ),
            )
        elif self.r == len(solution.routes):  # opening a new route
            assert solution.problem.demand[self.inserted_customer] <= solution.problem.capacity, (
                "Expected inserted customer demand to be less than or equal to vehicle capacity when opening a new route."
            )
            return edge_cost_delta(
                solution.problem,
                (),
                (
                    (solution.problem.depot, self.inserted_customer),
                    (self.inserted_customer, solution.problem.depot),
                ),
            )
        else:
            assert False, "Unexpected case in lower_bound_increment: route index is out of bounds."

    def d_j(self, solution: Solution) -> int:
        """Return the distance from the vehicles insertion location to the candidate customer."""
        if self.r < len(solution.routes):
            vehicle_location = solution.routes[self.r][self.i - 1] if self.i > 0 else solution.problem.depot
        else:
            vehicle_location = solution.problem.depot

        return solution.problem.get_dist(vehicle_location, self.inserted_customer)

    def _nearest_insertion_points(self, solution: Solution) -> list[tuple[int, int]]:
        """Return (distance, remaining capacity) for every insertion point, ordered from nearest to farthest.

        Unlike ParallelAddMove, every insertion point in every route is considered (not only the end of each
        route), plus opening a new route at the depot. The "vehicle location" of an insertion point is the node
        preceding it (the depot for position 0), and its capacity is the remaining capacity of that route.
        """
        problem = solution.problem
        candidates: list[tuple[int, int]] = []
        for r, route in enumerate(solution.routes):
            remaining = problem.capacity - solution.loads[r]
            for location in [problem.depot, *route]:
                candidates.append((problem.get_dist(location, self.inserted_customer), remaining))
        # A new route starting at the depot has the full capacity.
        candidates.append((problem.get_dist(problem.depot, self.inserted_customer), problem.capacity))
        candidates.sort(key=lambda c: c[0])
        return candidates

    def nvd(self, solution: Solution, closeness_index: int = 0) -> int:
        """Distance of the nearest vehicle to customer."""
        candidates = self._nearest_insertion_points(solution)
        # Fall back to the farthest available insertion point if fewer than closeness_index + 1 exist.
        return candidates[min(closeness_index, len(candidates) - 1)][0]

    def nvc(self, solution: Solution, closeness_index: int = 0) -> int:
        """Remaining capacity of the nearest vehicle to customer."""
        candidates = self._nearest_insertion_points(solution)
        return candidates[min(closeness_index, len(candidates) - 1)][1]


@final
class InsertionNeighbourhood(SupportsMoves[Solution, InsertionMove], SupportsFeatures[CvrpFeature]):
    def __init__(self, problem: Problem):
        self.problem = problem
        self._features = (
            CvrpFeature(
                "lbi",
                "Lower bound increment caused by the move.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.lower_bound_increment(solution),
            ),
            CvrpFeature(
                "d_j",
                "Distance from vehicle location to considered customer location",
                FeatureValueType.FLOAT,
                lambda move, solution: move.d_j(solution),
            ),
            CvrpFeature(
                "dem_j",
                "Demand of the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(solution.problem.demand[move.inserted_customer]),
            ),
            CvrpFeature(
                "vc",
                "Remaining capacity of the considered route.",
                FeatureValueType.FLOAT,
                lambda _, solution: float(
                    solution.problem.capacity - (solution.loads[-1] if solution.routes[-1] else 0)
                ),
            ),
            CvrpFeature(
                "ddc",
                "Distance from the depot to the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(solution.problem.depot, move.inserted_customer),
            ),
            CvrpFeature(
                "du_j",
                "Distance of the considered customer to the nearest unvisited customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: min(
                    [solution.problem.get_dist(move.inserted_customer, n) for n in solution.not_visited]
                ),
            ),
            CvrpFeature(
                "nvd",
                "Distance of the nearest vehicle to customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvd(solution, closeness_index=0),
            ),
            CvrpFeature(
                "nvc",
                "Remaining capacity of the nearest vehicle to customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvc(solution, closeness_index=0),
            ),
            CvrpFeature(
                "sad",
                "Distance of second closest available vehicle to the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvd(solution, closeness_index=1),
            ),
            CvrpFeature(
                "sac",
                "The capacity of the second closest available vehicle.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvc(solution, closeness_index=1),
            ),
        )

    def moves(self, solution: Solution) -> Iterable[InsertionMove]:
        for customer in sorted(solution.not_visited):
            for route in range(len(solution.routes) + 1):
                for position in range(len(solution.routes[route]) + 1 if route < len(solution.routes) else 1):
                    yield InsertionMove(self, customer, route, position)

    def features(self) -> tuple[CvrpFeature, ...]:
        return self._features


@final
class SequentialAddNeighbourhood(SupportsMoves[Solution, InsertionMove], SupportsFeatures[CvrpFeature]):
    def __init__(self, problem: Problem):
        self.problem = problem
        self._features = (
            CvrpFeature(
                "lbi",
                "Lower bound increment caused by the move.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.lower_bound_increment(solution),
            ),
            CvrpFeature(
                "d_j",
                "Distance from vehicle location to considered customer location",
                FeatureValueType.FLOAT,
                lambda move, solution: move.d_j(solution),
            ),
            CvrpFeature(
                "dem_j",
                "Demand of the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(solution.problem.demand[move.inserted_customer]),
            ),
            CvrpFeature(
                "vc",
                "Remaining capacity of the considered route.",
                FeatureValueType.FLOAT,
                lambda _, solution: float(
                    solution.problem.capacity - (solution.loads[-1] if solution.routes[-1] else 0)
                ),
            ),
            CvrpFeature(
                "ddc",
                "Distance from the depot to the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(solution.problem.depot, move.inserted_customer),
            ),
            CvrpFeature(
                "du_j",
                "Distance of the considered customer to the nearest unvisited customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: min(
                    [solution.problem.get_dist(move.inserted_customer, n) for n in solution.not_visited]
                ),
            ),
        )

    def moves(self, solution: Solution) -> Iterable[InsertionMove]:
        for j in sorted(solution.not_visited):
            for r in (len(solution.routes) - 1, len(solution.routes)):
                yield InsertionMove(self, j, r, len(solution.routes[r]) if r < len(solution.routes) else 0)

    def features(self) -> tuple[CvrpFeature, ...]:
        return self._features


class ParallelAddMove(InsertionMove):
    """A move that inserts a customer into a route in parallel with other moves."""

    def nearest_vehicle_locations(self, solution: Solution) -> list[int]:
        """Return the locations of the nearest vehicles to the inserted customer ordered from nearest to farthest (including the vehicle ready at the depot)."""
        vehicle_locations = {route[-1] for route in (solution.routes + [[solution.problem.depot]]) if route != []}
        sorted_indices = sorted(vehicle_locations, key=lambda l: solution.problem.get_dist(l, self.inserted_customer))

        return sorted_indices

    def nearest_vehicles(self, solution: Solution) -> list[int]:
        """Return the indices of the nearest vehicles to the inserted customer ordered from nearest to farthest (including the vehicle ready at the depot)."""
        n_routes = len(solution.routes)
        # Non-empty routes, plus the depot vehicle (index == n_routes).
        vehicle_indices = [i for i in range(n_routes) if solution.routes[i]] + [n_routes]

        def dist(i: int) -> float:
            location = solution.routes[i][-1] if i < n_routes else solution.problem.depot
            return solution.problem.get_dist(location, self.inserted_customer)

        return sorted(vehicle_indices, key=dist)

    def nvd(self, solution: Solution, closeness_index: int = 0) -> int:
        """Distance of the nearest vehicle to customer."""
        locations = self.nearest_vehicle_locations(solution)
        # Fall back to the farthest available vehicle if fewer than closeness_index + 1 exist.
        location = locations[min(closeness_index, len(locations) - 1)]
        return solution.problem.get_dist(location, self.inserted_customer)

    def nvc(self, solution: Solution, closeness_index: int = 0) -> int:
        """Remaining capacity of the nearest vehicle to customer."""
        nearest = self.nearest_vehicles(solution)
        nearest_vehicle_index = nearest[min(closeness_index, len(nearest) - 1)]
        if nearest_vehicle_index < len(solution.routes):
            return solution.problem.capacity - solution.loads[nearest_vehicle_index]
        else:
            return solution.problem.capacity  # depot vehicle has full capacity


@final
class ParallelAddNeighbourhood(SupportsMoves[Solution, ParallelAddMove], SupportsFeatures[CvrpFeature]):
    def __init__(self, problem: Problem):
        self.problem = problem
        self._features = (
            CvrpFeature(
                "lbi",
                "Lower bound increment caused by the move.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.lower_bound_increment(solution),
            ),
            CvrpFeature(
                "d_j",
                "Distance from vehicle location to considered customer location",
                FeatureValueType.FLOAT,
                lambda move, solution: move.d_j(solution),
            ),
            CvrpFeature(
                "dem_j",
                "Demand of the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(solution.problem.demand[move.inserted_customer]),
            ),
            CvrpFeature(
                "vc",
                "Remaining capacity of the considered route.",
                FeatureValueType.FLOAT,
                lambda _, solution: float(
                    solution.problem.capacity - (solution.loads[-1] if solution.routes[-1] else 0)
                ),
            ),
            CvrpFeature(
                "ddc",
                "Distance from the depot to the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(solution.problem.depot, move.inserted_customer),
            ),
            CvrpFeature(
                "du_j",
                "Distance of the considered customer to the nearest unvisited customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: min(
                    [solution.problem.get_dist(move.inserted_customer, n) for n in solution.not_visited]
                ),
            ),
            CvrpFeature(
                "nvd",
                "Distance of the nearest vehicle to customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvd(solution, closeness_index=0),
            ),
            CvrpFeature(
                "nvc",
                "Remaining capacity of the nearest vehicle to customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvc(solution, closeness_index=0),
            ),
            CvrpFeature(
                "sad",
                "Distance of second closest available vehicle to the considered customer.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvd(solution, closeness_index=1),
            ),
            CvrpFeature(
                "sac",
                "The capacity of the second closest available vehicle.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nvc(solution, closeness_index=1),
            ),
        )

    def moves(self, solution: Solution) -> Iterable[ParallelAddMove]:
        for j in sorted(solution.not_visited):
            for r in range(len(solution.routes) + 1):
                yield ParallelAddMove(self, j, r, len(solution.routes[r]) if r < len(solution.routes) else 0)

    def features(self) -> tuple[CvrpFeature, ...]:
        return self._features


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
        assert lbi is not None, "Lower bound increment should not be None for applicable move."
        solution.lb += lbi

        route_r1, route_r2 = self._merge_routes(solution)
        merged_route = route_r1 + route_r2
        load_r1, load_r2 = self._merge_loads(solution)
        merged_load = load_r1 + load_r2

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

    def lower_bound_increment(self, solution: Solution) -> int | None:
        load_r1, load_r2 = self._merge_loads(solution)
        route_r1, route_r2 = self._merge_routes(solution)
        if load_r1 + load_r2 > solution.problem.capacity:
            return None  # capacity violation

        return edge_cost_delta(
            solution.problem,
            (
                (solution.problem.depot, route_r2[0]),
                (route_r1[-1], solution.problem.depot),
            ),
            ((route_r1[-1], route_r2[0]),),
        )

    def _merge_routes(self: MergeMove, solution: Solution) -> tuple[list[int], list[int]]:
        route1 = solution.routes[self.r1] if isinstance(self.r1, int) else self.r1
        route2 = solution.routes[self.r2] if isinstance(self.r2, int) else self.r2
        return route1, route2

    def _merge_loads(self: MergeMove, solution: Solution) -> tuple[int, int]:
        load1 = solution.loads[self.r1] if isinstance(self.r1, int) else solution.problem.demand[self.r1[0]]
        load2 = solution.loads[self.r2] if isinstance(self.r2, int) else solution.problem.demand[self.r2[0]]
        return load1, load2

    def tail_of_first(self, solution: Solution) -> int:
        """Last customer of the first route (the end that gets joined)."""
        return self._merge_routes(solution)[0][-1]

    def head_of_second(self, solution: Solution) -> int:
        """First customer of the second route (the end that gets joined)."""
        return self._merge_routes(solution)[1][0]

    def nearest_alternative(self, solution: Solution, closeness_index: int = 0) -> tuple[int, int]:
        """Return (distance, remaining capacity) of the closeness_index-th nearest other route head.

        Heads are measured from the first route's tail and only routes other than the two being merged
        are considered. Falls back to the farthest available one if fewer than closeness_index + 1 exist,
        and to this move's own join distance and the second route's remaining capacity if there is none.
        O(number of routes).
        """
        problem = solution.problem
        tail = self.tail_of_first(solution)
        skip = {r for r in (self.r1, self.r2) if isinstance(r, int)}
        candidates = [
            (problem.get_dist(tail, route[0]), problem.capacity - solution.loads[k])
            for k, route in enumerate(solution.routes)
            if k not in skip and route
        ]
        if not candidates:
            return (
                problem.get_dist(tail, self.head_of_second(solution)),
                problem.capacity - self._merge_loads(solution)[1],
            )
        candidates.sort(key=lambda c: c[0])
        return candidates[min(closeness_index, len(candidates) - 1)]


@final
class MergingNeighbourhood(SupportsMoves[Solution, MergeMove], SupportsFeatures[CvrpFeature]):
    def __init__(self, problem: Problem):
        self.problem = problem
        self._features = (
            CvrpFeature(
                "lbi",
                "Lower bound increment caused by the move (negative of the Clarke-Wright saving).",
                FeatureValueType.FLOAT,
                lambda move, solution: move.lower_bound_increment(solution),
            ),
            CvrpFeature(
                "d_j",
                "Distance between the tail of the first route and the head of the second route (new edge).",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(
                    move.tail_of_first(solution), move.head_of_second(solution)
                ),
            ),
            CvrpFeature(
                "dem_1",
                "Load of the first route.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(move._merge_loads(solution)[0]),
            ),
            CvrpFeature(
                "dem_2",
                "Load of the second route.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(move._merge_loads(solution)[1]),
            ),
            CvrpFeature(
                "vc",
                "Remaining vehicle capacity after the merge.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(solution.problem.capacity - sum(move._merge_loads(solution))),
            ),
            CvrpFeature(
                "ddc_1",
                "Distance from the tail of the first route to the depot (edge removed by the merge).",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(move.tail_of_first(solution), solution.problem.depot),
            ),
            CvrpFeature(
                "ddc_2",
                "Distance from the depot to the head of the second route (edge removed by the merge).",
                FeatureValueType.FLOAT,
                lambda move, solution: solution.problem.get_dist(solution.problem.depot, move.head_of_second(solution)),
            ),
            CvrpFeature(
                "size_1",
                "Number of customers in the first route.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(len(move._merge_routes(solution)[0])),
            ),
            CvrpFeature(
                "size_2",
                "Number of customers in the second route.",
                FeatureValueType.FLOAT,
                lambda move, solution: float(len(move._merge_routes(solution)[1])),
            ),
            CvrpFeature(
                "n_routes",
                "Current number of routes in the solution.",
                FeatureValueType.FLOAT,
                lambda _, solution: float(len(solution.routes)),
            ),
            CvrpFeature(
                "capacity",
                "Vehicle capacity.",
                FeatureValueType.FLOAT,
                lambda _, solution: float(solution.problem.capacity),
            ),
            # nvd/nvc/sad/sac are O(number of routes log routes) per move.
            CvrpFeature(
                "nvd",
                "Distance from the first route's tail to the nearest head of any other route.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nearest_alternative(solution)[0],
            ),
            CvrpFeature(
                "nvc",
                "Remaining capacity of that nearest alternative route.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nearest_alternative(solution)[1],
            ),
            CvrpFeature(
                "sad",
                "Distance from the first route's tail to the second nearest head of any other route.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nearest_alternative(solution, closeness_index=1)[0],
            ),
            CvrpFeature(
                "sac",
                "Remaining capacity of that second nearest alternative route.",
                FeatureValueType.FLOAT,
                lambda move, solution: move.nearest_alternative(solution, closeness_index=1)[1],
            ),
        )

    def moves(self, solution: Solution) -> Iterable[MergeMove]:
        for r1 in range(len(solution.routes)):
            for r2 in range(r1 + 1, len(solution.routes)):
                yield MergeMove(self, r1, r2)
                yield MergeMove(self, r2, r1)

        for uc1 in solution.not_visited:
            for uc2 in solution.not_visited:
                if uc1 != uc2:
                    yield MergeMove(self, [uc1], [uc2])
                    yield MergeMove(self, [uc2], [uc1])

        for r1 in range(len(solution.routes)):
            for uc in solution.not_visited:
                yield MergeMove(self, r1, [uc])
                yield MergeMove(self, [uc], r1)

    def features(self) -> tuple[CvrpFeature, ...]:
        return self._features
