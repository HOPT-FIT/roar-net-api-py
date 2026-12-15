# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from enum import Enum
from typing import Protocol


class FeatureValueType(Enum):
    """The scalar value kinds returned by a ROAR-NET feature."""

    FLOAT = "double"
    INTEGER = "int"
    BOOLEAN = "bool"


class SupportsFeatureValueType(Protocol):
    def feature_value_type(self) -> FeatureValueType: ...
