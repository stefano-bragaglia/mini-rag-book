"""Draw the cast as a map: project vectors to two dimensions, and group them into clusters, in pure Python."""

import math
import random
from typing import TYPE_CHECKING

from minirag.vectors import dot
from minirag.vectors import mean
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.vectors import Vector

type Point = tuple[float, float]


def cluster(vectors: Sequence[Vector], k: int, *, seed: int = 0, rounds: int = 25) -> list[int]:
    """Group unit vectors into ``k`` clusters with k-means, comparing by cosine.

    >>> cluster([(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], k=2)[0] == cluster(
    ...     [(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], k=2
    ... )[1]
    True

    :param vectors: the vectors to group.
    :param k: the number of clusters; reduced to the number of vectors if larger.
    :param seed: the seed for choosing the first centres.
    :param rounds: the most iterations to run.
    :return: the cluster number of every vector.
    :raises ValueError: if ``k`` is less than 1.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    k = min(k, len(vectors))
    if not vectors:
        return []
    centres = [vectors[i] for i in random.Random(seed).sample(range(len(vectors)), k)]  # noqa: S311
    labels = [0] * len(vectors)
    for _ in range(rounds):
        new = [max(range(k), key=lambda c, v=v: dot(v, centres[c])) for v in vectors]
        if new == labels and _ > 0:
            break
        labels = new
        centres = _update(vectors, labels, centres)
    return labels


def project(vectors: Sequence[Vector], *, iterations: int = 60) -> list[Point]:
    """Project vectors onto their two directions of greatest spread (PCA, by power iteration).

    Nearby points on the map were nearby in the original space, though flattening always loses some distance.

    :param vectors: at least two vectors of the same length.
    :param iterations: how many power-iteration steps to run per axis.
    :return: one ``(x, y)`` per vector; all ``(0, 0)`` if there is no spread.
    """
    if len(vectors) < 2:
        return [(0.0, 0.0)] * len(vectors)
    centre = mean(vectors)
    rows = [tuple(a - b for a, b in zip(v, centre, strict=True)) for v in vectors]
    first = _axis(rows, iterations, [])
    second = _axis(rows, iterations, [first])
    return [(dot(r, first), dot(r, second)) for r in rows]


def _axis(rows: Sequence[Vector], iterations: int, taken: list[Vector]) -> Vector:
    """Find the direction of greatest variance orthogonal to the axes in ``taken``."""
    axis = _orthogonal(tuple(1.0 / (i + 1) for i in range(len(rows[0]))), taken)
    for _ in range(iterations):
        scores = [dot(r, axis) for r in rows]
        step = tuple(math.fsum(s * r[i] for s, r in zip(scores, rows, strict=True)) for i in range(len(axis)))
        step = _orthogonal(step, taken)
        if not any(step):
            return axis
        axis = normalize(step)
    return axis


def _orthogonal(vector: Vector, taken: Sequence[Vector]) -> Vector:
    for other in taken:
        weight = dot(vector, other)
        vector = tuple(a - weight * b for a, b in zip(vector, other, strict=True))
    return vector


def _update(vectors: Sequence[Vector], labels: Sequence[int], centres: list[Vector]) -> list[Vector]:
    updated = []
    for c, old in enumerate(centres):
        members = [v for v, label in zip(vectors, labels, strict=True) if label == c]
        updated.append(normalize(mean(members)) if members and any(mean(members)) else old)
    return updated
