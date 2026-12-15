# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol, TypeVar

from ..operations import (
    SupportsDescription,
    SupportsFeatureName,
    SupportsFeatureValue,
    SupportsFeatureValueType,
)

_MoveT = TypeVar("_MoveT", contravariant=True)
_SolutionT = TypeVar("_SolutionT", contravariant=True)


class Feature(
    SupportsFeatureValue[_MoveT, _SolutionT],
    SupportsFeatureName,
    SupportsFeatureValueType,
    SupportsDescription,
    Protocol,
): ...
