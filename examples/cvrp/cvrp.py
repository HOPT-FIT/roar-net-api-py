import argparse
import logging
import sys

from neighborhoods import (
    InsertionNeighbourhood,
    MergingNeighbourhood,
    ParallelAddNeighbourhood,
    SequentialAddNeighbourhood,
)
from problem import Problem

import roar_net_api.algorithms as alg
from roar_net_api.hyper_heuristics import GPConfig, GPStats, evolve_gp_scorer

logging.basicConfig(stream=sys.stderr, level="INFO", format="%(levelname)s;%(asctime)s;%(message)s")


def load_problem_from_file(filename):
    with open(filename, "r") as f:
        problem = Problem.from_textio(f)
    return problem


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--neighborhoods",
        nargs="+",
        choices=("seq_add", "par_add", "insert", "merge"),
        default=("seq_add", "par_add", "insert", "merge"),
        help="Neighborhoods to run (default: all three).",
    )
    args = parser.parse_args()
    return args


def train_problems():
    eil13 = load_problem_from_file("examples/cvrp/instances/eil22.vrp")
    eil51 = load_problem_from_file("examples/cvrp/instances/eil51.vrp")
    eilc76 = load_problem_from_file("examples/cvrp/instances/eilC76.vrp")
    xn101 = load_problem_from_file("examples/cvrp/instances/X/X-n101-k25.vrp")
    return [eil13, eilc76, eil51, xn101]
    # xn101 = load_problem_from_file("examples/cvrp/instances/X/X-n101-k25.vrp")
    # xn251 = load_problem_from_file("examples/cvrp/instances/X/X-n251-k28.vrp")
    # return [eil51, xn101, xn251]


def eval_problems():
    x_n_195 = load_problem_from_file("examples/cvrp/instances/X/X-n195-k51.vrp")
    x_n_233 = load_problem_from_file("examples/cvrp/instances/X/X-n233-k16.vrp")
    x_n_280 = load_problem_from_file("examples/cvrp/instances/X/X-n280-k17.vrp")
    x_n_327 = load_problem_from_file("examples/cvrp/instances/X/X-n327-k20.vrp")
    x_n_401 = load_problem_from_file("examples/cvrp/instances/X/X-n401-k29.vrp")
    x_n_420 = load_problem_from_file("examples/cvrp/instances/X/X-n420-k130.vrp")
    x_n_502 = load_problem_from_file("examples/cvrp/instances/X/X-n502-k39.vrp")
    x_n_586 = load_problem_from_file("examples/cvrp/instances/X/X-n586-k159.vrp")
    x_n_655 = load_problem_from_file("examples/cvrp/instances/X/X-n655-k131.vrp")
    x_n_749 = load_problem_from_file("examples/cvrp/instances/X/X-n749-k98.vrp")
    x_n_819 = load_problem_from_file("examples/cvrp/instances/X/X-n819-k171.vrp")
    x_n_916 = load_problem_from_file("examples/cvrp/instances/X/X-n916-k207.vrp")
    x_n_1001 = load_problem_from_file("examples/cvrp/instances/X/X-n1001-k43.vrp")
    return [x_n_195, x_n_233, x_n_280, x_n_327, x_n_401, x_n_420, x_n_502, x_n_586, x_n_655, x_n_749, x_n_819, x_n_916, x_n_1001]


if __name__ == "__main__":
    args = parse_args()

    train_problems = train_problems()

    neighbourhood_types = {
        "seq_add": SequentialAddNeighbourhood,
        "par_add": ParallelAddNeighbourhood,
        "insert": InsertionNeighbourhood,
        "merge": MergingNeighbourhood,
    }
    neighbourhoods = ((name, neighbourhood_types[name]) for name in args.neighborhoods)
    for name, neighbourhood_type in neighbourhoods:
        training_problems = train_problems
        for training_problem in training_problems:
            training_problem.c_nbhood = neighbourhood_type(training_problem)

        config = GPConfig(
            construction_algorithm=alg.greedy_construction,
            time_budget=32400.0,
            seed=42,
            training_problems=training_problems,
        )

        stats = GPStats()
        result = evolve_gp_scorer(training_problems[0], config=config, stats=stats)
        print(f"GP fitness evaluations: {stats.fitness_evaluations}, evolved scorer: {result.scorer}\n")

        for prob in training_problems + eval_problems():
            prob.c_nbhood = neighbourhood_type(prob)
            baseline = alg.greedy_construction(prob)
            with_evolver_scorer = alg.greedy_construction(prob, scorer=result.scorer)
            baseline = baseline.objective_value()
            evolved = with_evolver_scorer.objective_value()
            print(
                f"{prob.name} improvement: {(baseline - evolved) / baseline * 100:.2f}%, baseline: {baseline}, GP evolved scorer: {evolved}"
                + ("" if prob not in training_problems else " NOTE THIS INSTANCE IS IN THE TRAINING SET")
            )
