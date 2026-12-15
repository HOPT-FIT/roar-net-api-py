# SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol, TypeVar

from ..operations import (
    SupportsDescription,
    SupportsFeatures,
    SupportsMoves,
    SupportsRandomMove,
    SupportsRandomMovesWithoutReplacement,
)

_MoveT = TypeVar("_MoveT", covariant=True)
_SolutionT = TypeVar("_SolutionT", contravariant=True)
_FeatureT = TypeVar("_FeatureT", covariant=True)


class Neighbourhood(
    SupportsMoves[_SolutionT, _MoveT],
    SupportsRandomMovesWithoutReplacement[_SolutionT, _MoveT],
    SupportsRandomMove[_SolutionT, _MoveT],
    SupportsFeatures[_FeatureT],
    SupportsDescription,
    Protocol,
): ...
