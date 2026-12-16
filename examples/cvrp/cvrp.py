import logging
import sys
from logging import getLogger

from problem import Problem

import roar_net_api.algorithms as alg

log = getLogger(__name__)
logging.basicConfig(stream=sys.stderr, level="INFO", format="%(levelname)s;%(asctime)s;%(message)s")

if __name__ == "__main__":
    problem = Problem.from_textio(sys.stdin)
    print(f"Problem {problem.name} (n={problem.n}, capacity={problem.capacity})")

    solution = alg.greedy_construction(problem)
    log.info(f"Greedy construction: {alg.greedy_construction(problem).objective_value()}")
    print(f"Greedy construction: {solution.objective_value()}")

    print("end")
