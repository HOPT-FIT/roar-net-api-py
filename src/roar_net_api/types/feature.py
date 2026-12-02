# SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol, TypeVar

from ..operations import (
    SupportsDescription,
    SupportsFeatureName,
    SupportsFeatureValue,
)

_MoveT = TypeVar("_MoveT", contravariant=True)
_SolutionT = TypeVar("_SolutionT", contravariant=True)


class Feature(
    SupportsFeatureValue[_MoveT, _SolutionT],
    SupportsFeatureName,
    SupportsDescription,
    Protocol,
): ...
