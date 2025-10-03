"""Concrete Regorus type system used by the static RVM analyzer.

This module defines the type lattice used by the forthcoming static
inference engine.  The goal is to model the subset of the regorus
runtime types that appear in compiled RVM programs while remaining
amenable to structural reasoning.  Types are immutable and hashable so
that they can be memoised when specialising rule invocations.

The lattice deliberately avoids an unconstrained ``Any`` element – the
inference engine is expected to fail fast when it cannot determine a
concrete type.  A small ``UnknownType`` sentinel is still provided so
that intermediate computations can represent postponed obligations while
building the constraint graph; callers must discharge all unknowns
before publishing a final result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Iterator, Mapping, Optional, Tuple, List


class TypeInferenceError(RuntimeError):
    """Raised when incompatible types are merged or inspected."""


class PrimitiveKind(Enum):
    NULL = "null"
    BOOL = "bool"
    NUMBER = "number"
    STRING = "string"
    UNDEFINED = "undefined"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass(frozen=True)
class RegorusType:
    """Base class for all concrete regorus types."""

    def join(self, other: "RegorusType") -> "RegorusType":
        """Least upper bound of two compatible types.

        ``join`` is symmetric and idempotent: ``t.join(t) is t``.
        ``join`` must preserve immutability – callers can rely on the
        returned value being re-used where possible.
        """

        if self is other or self == other:
            return self
        raise TypeInferenceError(f"Cannot join incompatible types: {self} vs {other}")

    def is_unknown(self) -> bool:
        return False

    def ensure_concrete(self) -> None:
        if self.is_unknown():
            raise TypeInferenceError("Type inference produced an unresolved Unknown")


@dataclass(frozen=True)
class UnknownType(RegorusType):
    """Sentinel used internally while resolving recursive definitions."""

    def join(self, other: RegorusType) -> RegorusType:  # pragma: no cover - simple
        return other

    def is_unknown(self) -> bool:  # pragma: no cover - simple
        return True

    def __str__(self) -> str:  # pragma: no cover - simple
        return "<unknown>"


UNKNOWN = UnknownType()


@dataclass(frozen=True)
class PrimitiveType(RegorusType):
    kind: PrimitiveKind

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, PrimitiveType) and other.kind is self.kind:
            return self
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.kind.value


NULL_TYPE = PrimitiveType(PrimitiveKind.NULL)
BOOL_TYPE = PrimitiveType(PrimitiveKind.BOOL)
NUMBER_TYPE = PrimitiveType(PrimitiveKind.NUMBER)
STRING_TYPE = PrimitiveType(PrimitiveKind.STRING)
UNDEFINED_TYPE = PrimitiveType(PrimitiveKind.UNDEFINED)


@dataclass(frozen=True)
class NumberLiteral(RegorusType):
    """Precise numeric literal with optional interval metadata."""

    value: Optional[Tuple[Optional[float], Optional[float]]] = None

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, NumberLiteral):
            low1, high1 = self.value or (None, None)
            low2, high2 = other.value or (None, None)
            low: Optional[float]
            high: Optional[float]
            if low1 is None or low2 is None:
                low = low1 if low2 is None else low2
                if low1 is None or low2 is None:
                    low = None
            else:
                low = min(low1, low2)

            if high1 is None or high2 is None:
                high = None
            else:
                high = max(high1, high2)

            if low is None and high is None:
                return NUMBER_TYPE
            return NumberLiteral((low, high))

        if isinstance(other, PrimitiveType) and other.kind is PrimitiveKind.NUMBER:
            return other
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))

    def __str__(self) -> str:  # pragma: no cover - formatting
        if self.value is None:
            return "number"
        low, high = self.value
        parts = []
        if low is not None:
            parts.append(f"{low} ≤ x")
        if high is not None:
            parts.append(f"x ≤ {high}")
        return "number{" + ", ".join(parts) + "}"


@dataclass(frozen=True)
class ArrayType(RegorusType):
    element_type: RegorusType
    length_range: Tuple[Optional[int], Optional[int]] = (None, None)

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, ArrayType):
            element = self.element_type.join(other.element_type)
            min_len = _min_optional(self.length_range[0], other.length_range[0])
            max_len = _max_optional(self.length_range[1], other.length_range[1])
            return ArrayType(element, (min_len, max_len))
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))

    def __str__(self) -> str:  # pragma: no cover - formatting only
        lo, hi = self.length_range
        range_desc = "*"
        if lo is not None or hi is not None:
            lo_str = "0" if lo is None else str(lo)
            hi_str = "∞" if hi is None else str(hi)
            range_desc = f"[{lo_str}, {hi_str}]"
        return f"array<{self.element_type}; {range_desc}>"


@dataclass(frozen=True)
class SetType(RegorusType):
    element_type: RegorusType
    size_range: Tuple[Optional[int], Optional[int]] = (None, None)

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, SetType):
            element = self.element_type.join(other.element_type)
            min_len = _min_optional(self.size_range[0], other.size_range[0])
            max_len = _max_optional(self.size_range[1], other.size_range[1])
            return SetType(element, (min_len, max_len))
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))

    def __str__(self) -> str:  # pragma: no cover - formatting only
        lo, hi = self.size_range
        range_desc = "*"
        if lo is not None or hi is not None:
            lo_str = "0" if lo is None else str(lo)
            hi_str = "∞" if hi is None else str(hi)
            range_desc = f"[{lo_str}, {hi_str}]"
        return f"set<{self.element_type}; {range_desc}>"


@dataclass(frozen=True)
class ObjectField:
    type: RegorusType
    required: bool = False

    def join(self, other: "ObjectField") -> "ObjectField":
        return ObjectField(
            type=self.type.join(other.type),
            required=self.required and other.required,
        )


@dataclass(frozen=True)
class ObjectType(RegorusType):
    fields: Mapping[str, ObjectField] = field(default_factory=dict)
    additional: Optional[RegorusType] = None

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, ObjectType):
            merged: Dict[str, ObjectField] = {}
            all_keys = set(self.fields) | set(other.fields)
            for key in sorted(all_keys):
                left = self.fields.get(key)
                right = other.fields.get(key)
                if left and right:
                    merged[key] = left.join(right)
                elif left:
                    merged[key] = ObjectField(left.type, required=False)
                elif right:
                    merged[key] = ObjectField(right.type, required=False)
            if self.additional and other.additional:
                additional = self.additional.join(other.additional)
            else:
                additional = self.additional or other.additional
            return ObjectType(merged, additional)
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))

    def __str__(self) -> str:  # pragma: no cover - formatting only
        fields_desc = ", ".join(
            f"{name}{'' if field.required else '?'}: {field.type}"
            for name, field in sorted(self.fields.items())
        )
        if self.additional:
            return f"object{{{fields_desc}; ...: {self.additional}}}"
        return f"object{{{fields_desc}}}"


@dataclass(frozen=True)
class FunctionType(RegorusType):
    params: Tuple[RegorusType, ...]
    result: RegorusType

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, FunctionType):
            if len(self.params) != len(other.params):
                raise TypeInferenceError(
                    "Cannot join functions with incompatible arity"
                )
            params = tuple(lhs.join(rhs) for lhs, rhs in zip(self.params, other.params))
            result = self.result.join(other.result)
            return FunctionType(params, result)
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))


@dataclass(frozen=True)
class IteratorType(RegorusType):
    """Represents iterator constructs such as comprehensions."""

    element: RegorusType
    key: Optional[RegorusType] = None

    def join(self, other: RegorusType) -> RegorusType:
        if isinstance(other, IteratorType):
            key_type: Optional[RegorusType]
            if self.key and other.key:
                key_type = self.key.join(other.key)
            else:
                key_type = self.key or other.key
            return IteratorType(self.element.join(other.element), key_type)
        if isinstance(other, UnionType):
            return other.join(self)
        return UnionType.from_members((self, other))


@dataclass(frozen=True)
class UnionType(RegorusType):
    members: Tuple[RegorusType, ...]

    def __post_init__(self):
        object.__setattr__(self, "members", _canonicalise_members(self.members))
        if len(self.members) == 1:
            raise ValueError("UnionType must contain > 1 member; use the member directly")
        if any(isinstance(m, UnionType) for m in self.members):
            raise ValueError("Nested UnionTypes should be flattened")

    def join(self, other: RegorusType) -> RegorusType:
        if other in self.members:
            return self
        if isinstance(other, UnionType):
            return UnionType.from_members(self.members + other.members)
        return UnionType.from_members(self.members + (other,))

    @staticmethod
    def from_members(members: Iterable[RegorusType]) -> RegorusType:
        expanded: Tuple[RegorusType, ...] = _canonicalise_members(tuple(members))
        if not expanded:
            raise TypeInferenceError("Cannot build a union from an empty set")
        if len(expanded) == 1:
            return expanded[0]
        return UnionType(expanded)

    def __str__(self) -> str:  # pragma: no cover - formatting
        return " | ".join(str(m) for m in self.members)


def _canonicalise_members(members: Tuple[RegorusType, ...]) -> Tuple[RegorusType, ...]:
    """Deduplicate members while preserving a stable ordering."""

    unique: List[RegorusType] = []
    for member in members:
        if isinstance(member, UnionType):
            raise TypeError("Union members must be flattened before canonicalisation")
        if any(existing == member for existing in unique):
            continue
        unique.append(member)
    return tuple(unique)


def _min_optional(lhs: Optional[int], rhs: Optional[int]) -> Optional[int]:
    if lhs is None and rhs is None:
        return None
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return min(lhs, rhs)


def _max_optional(lhs: Optional[int], rhs: Optional[int]) -> Optional[int]:
    if lhs is None or rhs is None:
        return None
    return max(lhs, rhs)


def literal_type(value: object) -> RegorusType:
    """Map Python literal values to concrete regorus types."""

    if value is None:
        return NULL_TYPE
    if isinstance(value, bool):
        return BOOL_TYPE
    if isinstance(value, (int, float)):
        return NumberLiteral((float(value), float(value)))
    if isinstance(value, str):
        return STRING_TYPE
    if isinstance(value, list):
        element_types = tuple(literal_type(v) for v in value)
        element = UnionType.from_members(element_types) if element_types else UNKNOWN
        return ArrayType(element, (len(value), len(value)))
    if isinstance(value, dict):
        fields = {
            name: ObjectField(literal_type(field_value), required=True)
            for name, field_value in value.items()
        }
        return ObjectType(fields)
    raise TypeInferenceError(f"Unsupported literal for type inference: {value!r}")
