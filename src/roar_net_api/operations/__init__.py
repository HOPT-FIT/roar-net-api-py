# SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from .apply_move import SupportsApplyMove
from .construction_neighbourhood import SupportsConstructionNeighbourhood
from .copy_solution import SupportsCopySolution
from .description import SupportsDescription
from .destruction_neighbourhood import SupportsDestructionNeighbourhood
from .empty_solution import SupportsEmptySolution
from .feature_name import SupportsFeatureName
from .feature_value import SupportsFeatureValue
from .feature_value_type import FeatureValueType, SupportsFeatureValueType
from .features import SupportsFeatures
from .heuristic_solution import SupportsHeuristicSolution
from .invert_move import SupportsInvertMove
from .local_neighbourhood import SupportsLocalNeighbourhood
from .lower_bound import SupportsLowerBound
from .lower_bound_increment import SupportsLowerBoundIncrement
from .moves import SupportsMoves
from .objective_value import SupportsObjectiveValue
from .objective_value_increment import SupportsObjectiveValueIncrement
from .random_move import SupportsRandomMove
from .random_moves_without_replacement import SupportsRandomMovesWithoutReplacement
from .random_solution import SupportsRandomSolution

__all__ = [
    "FeatureValueType",
    "SupportsApplyMove",
    "SupportsConstructionNeighbourhood",
    "SupportsCopySolution",
    "SupportsDescription",
    "SupportsDestructionNeighbourhood",
    "SupportsEmptySolution",
    "SupportsFeatureName",
    "SupportsFeatureValue",
    "SupportsFeatureValueType",
    "SupportsFeatures",
    "SupportsHeuristicSolution",
    "SupportsInvertMove",
    "SupportsLocalNeighbourhood",
    "SupportsLowerBound",
    "SupportsLowerBoundIncrement",
    "SupportsMoves",
    "SupportsObjectiveValue",
    "SupportsObjectiveValueIncrement",
    "SupportsRandomMove",
    "SupportsRandomMovesWithoutReplacement",
    "SupportsRandomSolution",
]
