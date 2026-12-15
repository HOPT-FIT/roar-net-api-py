# SPDX-FileCopyrightText: © 2026 David Sedlák <isedlak@fit.vut.cz>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, make_dataclass
from enum import Enum
from typing import Annotated, Any, cast

from geneticengine.grammar.decorators import abstract
from geneticengine.grammar.grammar import Grammar, extract_grammar
from geneticengine.grammar.metahandlers.floats import FloatRange

from ..operations import FeatureValueType


class GPValueType(Enum):
    """Expression value types used by the GP grammar."""

    NUMBER = "number"
    BOOLEAN = "boolean"


PrimitiveValue = int | float | bool
PrimitiveEvaluator = Callable[..., PrimitiveValue | None]


@dataclass(frozen=True)
class PrimitiveSpec:
    """A typed GP operation that can be added to or used instead of the default primitive set.

    Eager primitives receive evaluated positional arguments. Lazy primitives receive zero-argument
    callables for their arguments and may evaluate only the branches they need. The built-in
    ``if_then_else``, ``and``, and ``or`` primitives use lazy evaluation.
    """

    name: str
    input_types: tuple[GPValueType, ...]
    output_type: GPValueType
    evaluator: PrimitiveEvaluator
    description: str = ""
    symbol: str | None = None
    lazy: bool = False

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"Primitive name must be a valid identifier: {self.name!r}")
        if not self.input_types:
            raise ValueError("Primitives must have at least one argument; use constants for terminals.")


@abstract
class NumExpr(ABC):
    @abstractmethod
    def evaluate(self, move: Any, solution: Any) -> float | None: ...

    @abstractmethod
    def render(self) -> str: ...


@abstract
class BoolExpr(ABC):
    @abstractmethod
    def evaluate(self, move: Any, solution: Any) -> bool | None: ...

    @abstractmethod
    def render(self) -> str: ...


@dataclass
class Constant(NumExpr):
    value: Annotated[float, FloatRange(-2.0, 2.0)]

    def evaluate(self, move: Any, solution: Any) -> float:
        return self.value

    def render(self) -> str:
        return f"{self.value:.4g}"


def _validate_result(spec: PrimitiveSpec, value: PrimitiveValue | None) -> float | bool | None:
    if value is None:
        return None
    if spec.output_type is GPValueType.BOOLEAN:
        if not isinstance(value, bool):
            raise TypeError(f"Boolean primitive {spec.name!r} returned {type(value).__name__}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Numeric primitive {spec.name!r} returned {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        return 1e12
    return number


def _expression_type(value_type: GPValueType) -> type[NumExpr | BoolExpr]:
    return NumExpr if value_type is GPValueType.NUMBER else BoolExpr


def _feature_type(feature: Any) -> GPValueType:
    declared = feature.feature_value_type()
    if declared is FeatureValueType.BOOLEAN:
        return GPValueType.BOOLEAN
    return GPValueType.NUMBER


def _safe_divide(left: float, right: float) -> float:
    return left / right if abs(right) > 1e-12 else left


def _if_then_else(
    condition: Callable[[], bool | None],
    then_value: Callable[[], float | None],
    else_value: Callable[[], float | None],
) -> float | None:
    result = condition()
    if result is None:
        return None
    return then_value() if result else else_value()


def _and(
    left: Callable[[], bool | None],
    right: Callable[[], bool | None],
) -> bool | None:
    first = left()
    if first is None or not first:
        return first
    return right()


def _or(
    left: Callable[[], bool | None],
    right: Callable[[], bool | None],
) -> bool | None:
    first = left()
    if first is None or first:
        return first
    return right()


DEFAULT_PRIMITIVES: tuple[PrimitiveSpec, ...] = (
    PrimitiveSpec(
        "add",
        (GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.NUMBER,
        lambda a, b: a + b,
        symbol="+",
    ),
    PrimitiveSpec(
        "subtract",
        (GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.NUMBER,
        lambda a, b: a - b,
        symbol="-",
    ),
    PrimitiveSpec(
        "multiply",
        (GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.NUMBER,
        lambda a, b: a * b,
        symbol="*",
    ),
    PrimitiveSpec("protected_divide", (GPValueType.NUMBER, GPValueType.NUMBER), GPValueType.NUMBER, _safe_divide),
    PrimitiveSpec("minimum", (GPValueType.NUMBER, GPValueType.NUMBER), GPValueType.NUMBER, min),
    PrimitiveSpec("maximum", (GPValueType.NUMBER, GPValueType.NUMBER), GPValueType.NUMBER, max),
    PrimitiveSpec("negate", (GPValueType.NUMBER,), GPValueType.NUMBER, lambda value: -value),
    PrimitiveSpec("absolute", (GPValueType.NUMBER,), GPValueType.NUMBER, abs),
    PrimitiveSpec(
        "less_than",
        (GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.BOOLEAN,
        lambda a, b: a < b,
        symbol="<",
    ),
    PrimitiveSpec(
        "less_equal",
        (GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.BOOLEAN,
        lambda a, b: a <= b,
        symbol="<=",
    ),
    PrimitiveSpec("and", (GPValueType.BOOLEAN, GPValueType.BOOLEAN), GPValueType.BOOLEAN, _and, lazy=True),
    PrimitiveSpec("or", (GPValueType.BOOLEAN, GPValueType.BOOLEAN), GPValueType.BOOLEAN, _or, lazy=True),
    PrimitiveSpec("not", (GPValueType.BOOLEAN,), GPValueType.BOOLEAN, lambda value: not value),
    PrimitiveSpec(
        "if_then_else",
        (GPValueType.BOOLEAN, GPValueType.NUMBER, GPValueType.NUMBER),
        GPValueType.NUMBER,
        _if_then_else,
        lazy=True,
    ),
)


def _build_feature_terminal(feature: Any) -> type[NumExpr] | type[BoolExpr]:
    value_type = _feature_type(feature)
    base = _expression_type(value_type)
    suffix = re.sub(r"\W+", "_", feature.feature_name())
    name = f"Feature_{suffix}"

    namespace: dict[str, Any] = {"render": lambda self: feature.feature_name()}
    if value_type is GPValueType.NUMBER:

        def evaluate_number(self: Any, move: Any, solution: Any) -> float | None:
            value = feature.feature_value(move, solution)
            if value is None:
                return None
            if isinstance(value, bool):
                raise TypeError(f"Feature {feature.feature_name()!r} declares a numeric type but returned bool")
            return float(value)

        namespace["evaluate"] = evaluate_number
    else:

        def evaluate_boolean(self: Any, move: Any, solution: Any) -> bool | None:
            value = feature.feature_value(move, solution)
            if value is None:
                return None
            if not isinstance(value, bool):
                raise TypeError(f"Feature {feature.feature_name()!r} declares bool but returned {type(value).__name__}")
            return value

        namespace["evaluate"] = evaluate_boolean

    return make_dataclass(name, [], bases=(base,), namespace=namespace)


def _build_primitive_node(spec: PrimitiveSpec) -> type[NumExpr] | type[BoolExpr]:
    result_base = _expression_type(spec.output_type)
    argument_fields = [
        (f"arg_{index}", _expression_type(argument_type)) for index, argument_type in enumerate(spec.input_types)
    ]

    def evaluate(self: Any, move: Any, solution: Any) -> float | bool | None:
        def argument_value(index: int) -> float | bool | None:
            child = getattr(self, f"arg_{index}")
            return cast(float | bool | None, child.evaluate(move, solution))

        if spec.lazy:
            lazy_arguments = tuple(lambda index=index: argument_value(index) for index in range(len(spec.input_types)))
            value = spec.evaluator(*lazy_arguments)
        else:
            eager_arguments = tuple(argument_value(index) for index in range(len(spec.input_types)))
            if any(argument is None for argument in eager_arguments):
                return None
            value = spec.evaluator(*eager_arguments)
        return _validate_result(spec, value)

    def render(self: Any) -> str:
        children = [getattr(self, f"arg_{index}").render() for index in range(len(spec.input_types))]
        if spec.symbol is not None and len(children) == 2:
            return f"({children[0]} {spec.symbol} {children[1]})"
        return f"{spec.name}({', '.join(children)})"

    return make_dataclass(
        f"Primitive_{spec.name}",
        argument_fields,
        bases=(result_base,),
        namespace={"evaluate": evaluate, "render": render},
    )


@dataclass(frozen=True)
class GPGrammar:
    grammar: Grammar
    numeric_feature_terminals: tuple[type[NumExpr], ...]


def build_gp_grammar(
    features: Sequence[Any],
    primitives: Sequence[PrimitiveSpec] = DEFAULT_PRIMITIVES,
) -> GPGrammar:
    """Build a strongly typed GeneticEngine grammar from feature terminals and primitive specifications."""
    names = [feature.feature_name() for feature in features]
    if any(not name.isidentifier() for name in names):
        raise ValueError("Feature names must be valid identifiers to be used as GP terminals.")
    if len(names) != len(set(names)):
        raise ValueError("Feature names must be unique within a construction neighbourhood.")

    primitive_names = [primitive.name for primitive in primitives]
    if len(primitive_names) != len(set(primitive_names)):
        raise ValueError("Primitive names must be unique within a GP primitive set.")

    feature_terminals = [_build_feature_terminal(feature) for feature in features]
    numeric_terminals = tuple(terminal for terminal in feature_terminals if issubclass(terminal, NumExpr))
    productions: list[type[Any]] = [Constant, *feature_terminals]
    productions.extend(_build_primitive_node(primitive) for primitive in primitives)
    grammar = extract_grammar(productions, NumExpr)
    return GPGrammar(grammar, numeric_terminals)
