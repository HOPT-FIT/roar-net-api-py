<!--
SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>

SPDX-License-Identifier: CC-BY-4.0
-->

# ROAR-NET API - Python

This repository contains a library with the python implementation of
the ROAR-NET API Specification and several algorithms. You can find
the full specification in the
[roar-net-api-spec](https://github.com/roar-net/roar-net-api-spec)
repository.

## Contents

This library contains protocol types for all operations in the
specification, and several algorithms that are currently supported by
the specification.

### Protocol types

Protocol types for the operations in the ROAR-NET API Specification
are defined in the module
[roar_net_api.operations](https://github.com/roar-net/roar-net-api-py/tree/main/src/roar_net_api/operations).
For example, the operation
[apply_move](https://github.com/roar-net/roar-net-api-py/tree/main/src/roar_net_api/operations/apply_move.py)
is defined in a protocol `SupportsApplyMove`.

This library considers an object-oriented approach, such that
operations should be implemented by a class of the first argument
type. For example, for the operation:

```text
apply_move(Move, Solution) -> Solution
```

we consider that it should be implemented as part of the class `Move`,
which means that the protocol type is defined as:

```python
SolutionT = TypeVar("SolutionT")

class SupportsApplyMove(Protocol[SolutionT]):
    def apply_move(self, solution: SolutionT) -> SolutionT: ...
```

### Algorithms

We support several algorithms that can be implemented following the
ROAR-NET API Specification. You can find the algorithms in the module
[roar_net_api.algorithms](https://github.com/roar-net/roar-net-api-py/tree/main/src/roar_net_api/algorithms). Here
is the current list of supported algorithms:

- Beam search: `beam_search`
- Best improvement: `best_improvement`
- First improvement: `first_improvement`
- GP constructive hyper-heuristic: `gp_hyper_heuristic`, `evolve_gp_scorer`
- GRASP: `grasp`
- Greedy construction: `greedy_construction`
- Random local search: `rls`
- Simulated annealing: `sa`

### Genetic Programming for constructive search

The GP extension evolves a callable move scorer from the features exposed
by a construction neighbourhood. Features are problem-model terminals;
the GP primitive set is configured separately:

```python
import roar_net_api.algorithms as alg
from roar_net_api.hyper_heuristics import (
    DEFAULT_PRIMITIVES,
    GPConfig,
    GPValueType,
    PrimitiveSpec,
    evolve_gp_scorer,
)

ratio = PrimitiveSpec(
    name="ratio",
    input_types=(GPValueType.NUMBER, GPValueType.NUMBER),
    output_type=GPValueType.NUMBER,
    evaluator=lambda a, b: a / b if b != 0 else a,
    description="Protected ratio of two numeric expressions.",
)
config = GPConfig(primitives=DEFAULT_PRIMITIVES + (ratio,))
result = evolve_gp_scorer(problem, config=config)
solution = result.solution
scorer = result.scorer
```

By default, GP evaluates each scorer by comparing the configured
`construction_algorithm` with and without that scorer. The per-instance
fitness is `(candidate - baseline) / max(abs(baseline), 1)`, and the
per-instance values are combined with their arithmetic mean. A negative
per-instance score indicates an improvement. `result.fitness` is the
aggregate training fitness.
`result.objective_value` is the target solution's raw objective value.

`construction_algorithm` must accept a `scorer` keyword argument. The built-in
scorer-aware choices are `greedy_construction`, and `beam_search`.
Use `functools.partial` to bind
parameters such as beam search's width. Custom callbacks replace per-instance
evaluation and aggregation separately:

```python
def instance_fitness(scorer, problem, solution):
    # Evaluate with one or more algorithms and return one scalar.
    greedy_start = (
        solution.copy_solution() if solution is not None else None
    )
    beam_start = (
        solution.copy_solution() if solution is not None else None
    )
    greedy_solution = alg.greedy_construction(
        problem=problem,
        solution=greedy_start,
        scorer=scorer,
    )
    beam_solution = alg.beam_search(
        problem=problem,
        solution=beam_start,
        scorer=scorer,
        bw=10,
    )
    greedy_objective = greedy_solution.objective_value()
    beam_objective = beam_solution.objective_value()
    if greedy_objective is None or beam_objective is None:
        return float("inf")
    return (greedy_objective + beam_objective) / 2


def worst_instance(scores):
    return max(scores)


config = GPConfig(
    instance_fitness=instance_fitness,
    fitness_aggregator=worst_instance,
)
```

`instance_fitness` receives `(scorer, problem, solution)`. The optional
`solution` is a copy of the initial target solution, if supplied.
The callback returns a scalar to minimise.
`fitness_aggregator` combines scores and returns a scalar to minimise.
Custom evaluation is responsible for normalisation.

`Feature.feature_value_type()` declares whether a feature is numeric or
Boolean. GP evaluates feature terminals only when they are reached in an
expression, and conditional primitives evaluate only the selected branch.
User-defined ordinary primitives are eager; custom lazy control-flow
primitives can accept zero-argument callables for their arguments.
For training across several problem instances, feature descriptors must
share the same ordered names and types and compute values from the supplied
move and solution rather than capturing one instance.

## Using

### Adding it to your project

To use this library add it to your project. For example, to add it to
a `uv` project you can do:

```bash
uv add roar-net-api
```

Alternatively, you can add it to a `requirements.txt` file or install
it with `pip` manually.

### Implement a model

To implement a model, we recommend that you take advantage of python
type hints to warn you about potential issues. For example, if you
would like your problem class to support the operations
`empty_solution` and `constructive_neighbourhood`, you can inherit
from the protocol types for these operations to get type checking, for
example:

```python
from roar_net_api.operations import SupportsEmptySolution, SupportsConstructiveNeighbourhood


class ConstructiveNeighbourhood: ...


class Solution: ...


class Problem(SupportsEmptySolution[Solution], SupportsConstructiveNeighbourhood[ConstructiveNeighbourhood]):
    def empty_solution(self) -> Solution: ...

    def constructive_neighbourhood(self) -> ConstructiveNeighbourhood: ...
```

where `...` would be for your implementation.

If you do this, your editor/IDE can inform you of potential issues in
the implementation.

For a full example, see the
[tsp.py](https://github.com/roar-net/roar-net-api-py/blob/main/examples/tsp/tsp.py)
file in the examples folder, which implements a model for the
travelling salesman problem that can be solved by all algorithms.

## Development

This library targets Python 3.11, in order to support the latest
version of `pypy` which allows for faster execution of algorithms. As
such, make sure to test your changes with the latest version of
`pypy`.

The project is managed with `uv`, please follow the instructions on
their [website](https://docs.astral.sh/uv/) to install it.

The code is checked with the following linters:

- `ruff`
- `mypy` in `strict` mode

Pull requests are checked against these linters.

## Copyright and license

Copyright and licence information is declared for each file using the
REUSE Specification Version 3.3. Use of any material must comply with
its licence.

## Acknowledgments

This project is based upon work from COST Action [Randomised
Optimisation Algorithms Research Network
(ROAR-NET)](https://www.roar-net.eu/), CA22137, supported by COST
(European Cooperation in Science and Technology).

COST ([European Cooperation in Science and
Technology](https://www.cost.eu)) is a funding agency for research and
innovation networks. Our Actions help connect research initiatives
across Europe and enable scientists to grow their ideas by sharing
them with their peers. This boosts their research, career and
innovation.

<br/>
<img
  src="https://raw.githubusercontent.com/roar-net/.github/refs/heads/main/images/costeu.png"
  alt="COST and European Union Logos"
  width=460px
/>
