"""Do the vector arithmetic of the book in pure Python: dot product, cosine, and a compact binary form."""

import array
import base64
import math
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

type Vector = tuple[float, ...]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine of the angle between two vectors: 1 for the same direction, 0 for unrelated.

    >>> round(cosine((1.0, 0.0), (1.0, 1.0)), 4)
    0.7071

    :param a: the first vector.
    :param b: the second vector, of the same length.
    :return: the cosine similarity; 0.0 if either vector is all zeros.
    :raises ValueError: if the lengths differ.
    """
    denominator = norm(a) * norm(b)
    return dot(a, b) / denominator if denominator else 0.0


def decode(text: str) -> Vector:
    """Turn the Base64 text made by :func:`encode` back into a vector.

    >>> decode(encode((1.5, -2.0)))
    (1.5, -2.0)

    :param text: the Base64 text.
    :return: the vector, in float32 precision.
    :raises ValueError: if the text is not valid Base64 or not a whole number of float32 values.
    """
    return unpack(base64.b64decode(text, validate=True))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the dot product of two vectors.

    >>> dot((1.0, 2.0), (3.0, 4.0))
    11.0

    :param a: the first vector.
    :param b: the second vector, of the same length.
    :return: the sum of the products of matching entries.
    :raises ValueError: if the lengths differ.
    """
    return math.sumprod(a, b)


def encode(vector: Sequence[float]) -> str:
    """Pack a vector as float32 and return it as Base64 text, four bytes per number.

    :param vector: the vector.
    :return: ASCII text, a third larger than the raw bytes and much smaller than JSON numbers.
    """
    return base64.b64encode(pack(vector)).decode("ascii")


def mean(vectors: Sequence[Sequence[float]]) -> Vector:
    """Return the component-wise average of some vectors.

    >>> mean([(0.0, 2.0), (2.0, 4.0)])
    (1.0, 3.0)

    :param vectors: at least one vector, all of the same length.
    :return: the centroid.
    :raises ValueError: if there are no vectors or the lengths differ.
    """
    if not vectors:
        raise ValueError("mean of no vectors")
    return tuple(math.fsum(column) / len(vectors) for column in zip(*vectors, strict=True))


def norm(a: Iterable[float]) -> float:
    """Return the length of a vector.

    >>> norm((3.0, 4.0))
    5.0

    :param a: the vector.
    :return: its Euclidean norm.
    """
    return math.hypot(*a)


def normalize(a: Sequence[float]) -> Vector:
    """Scale a vector to length 1, so that the dot product of two such vectors is their cosine.

    >>> normalize((3.0, 4.0))
    (0.6, 0.8)

    :param a: a non-zero vector.
    :return: the unit vector in the same direction.
    :raises ValueError: if ``a`` is all zeros.
    """
    length = norm(a)
    if not length:
        raise ValueError("cannot normalize the zero vector")
    return tuple(x / length for x in a)


def pack(vector: Sequence[float]) -> bytes:
    """Pack a vector as little-endian float32 bytes.

    :param vector: the vector.
    :return: four bytes per entry.
    """
    values = array.array("f", vector)
    if sys.byteorder == "big":  # pragma: no cover - the machines we target are little-endian
        values.byteswap()
    return values.tobytes()


def round32(vector: Sequence[float]) -> Vector:
    """Round every entry to float32 precision, the precision at which vectors are stored.

    >>> round32((0.1,))
    (0.10000000149011612,)

    :param vector: the vector.
    :return: the same vector as it will come back from storage.
    """
    return unpack(pack(vector))


def unpack(data: bytes) -> Vector:
    """Turn the bytes made by :func:`pack` back into a vector.

    :param data: little-endian float32 bytes.
    :return: the vector.
    :raises ValueError: if the length is not a multiple of four.
    """
    values = array.array("f")
    values.frombytes(data)
    if sys.byteorder == "big":  # pragma: no cover
        values.byteswap()
    return tuple(values)
