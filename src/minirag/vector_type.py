"""Define the ``Vector`` column type that lets minidb store embeddings."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import override

from minidb.errors import DomainError
from minidb.types import Type

from minirag.vectors import decode
from minirag.vectors import encode
from minirag.vectors import round32

if TYPE_CHECKING:
    from minidb.values import Primitive
    from minidb.values import Value

    from minirag.vectors import Vector


@dataclass(frozen=True)
class VectorType(Type[tuple[float, ...]]):
    """Hold a fixed-size vector of finite floats, stored with float32 precision.

    Input may be any sequence of numbers; the canonical value is a tuple, which
    is immutable and hashable. In a snapshot or log the vector is Base64 text.

    >>> VectorType(2).normalize([1, 0.5])
    (1.0, 0.5)

    :param dim: the number of entries every value must have.
    """

    dim: int
    exact_types: ClassVar[tuple[type, ...]] = (tuple,)

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("dim must be at least 1")

    @override
    def coerce(self, value: object) -> Vector:
        if isinstance(value, str | bytes) or not isinstance(value, Iterable):
            raise self.error(value, "expected a sequence of numbers")
        try:
            return round32([float(x) for x in value])
        except TypeError, ValueError:
            raise self.error(value, "entries must be numbers") from None

    @override
    def from_primitive(self, value: Primitive) -> Vector | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise self.error(value, "expected Base64 text")
        try:
            result = decode(value)
        except ValueError:
            raise self.error(value, "not a valid encoded vector") from None
        self.validate(result)
        return result

    @override
    def to_primitive(self, value: Value | None) -> Primitive:
        return encode(value) if isinstance(value, tuple) else None

    @override
    def validate(self, value: object) -> None:
        super().validate(value)
        if not isinstance(value, tuple):
            return
        if len(value) != self.dim:
            raise DomainError(f"{value[:3]!r}... has {len(value)} entries, expected {self.dim}")
        if not all(math.isfinite(x) for x in value):
            raise self.error(value, "NaN and infinities are not allowed")
