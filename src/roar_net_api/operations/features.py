# SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Protocol, TypeVar

Feature = TypeVar("Feature", covariant=True)


class SupportsFeatures(Protocol[Feature]):
    def features(self) -> Sequence[Feature]: ...
