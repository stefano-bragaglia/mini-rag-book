"""Define what an embedder is, and the dependency-free embedder used for tests and first steps."""

import hashlib
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.text import tokenize
from minirag.vectors import Vector
from minirag.vectors import normalize
from minirag.vectors import round32

if TYPE_CHECKING:
    from collections.abc import Sequence


class Embedder(Protocol):
    """Describe anything that turns text into vectors.

    Many retrieval models want queries and documents prepared differently
    (a query prefix, for example), so the two have separate methods.

    :ivar name: an identifier of the model, used to keep stored vectors apart.
    :ivar dim: the length of every vector.
    """

    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages that will be stored and searched.

        :param texts: the passages.
        :return: one unit-length vector per text, in order.
        """
        ...

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed questions that will be matched against stored passages.

        :param texts: the queries.
        :return: one unit-length vector per text, in order.
        """
        ...


class HashingEmbedder:
    """Embed text by feature hashing: every word and word pair adds to one of ``dim`` buckets.

    No model and no download: the vector is a bag of words squeezed into a fixed size, so
    texts that *share words* are close and texts that merely *mean* the same are not. That
    is exactly the limit that real embedding models remove; see Chapter 2.

    >>> e = HashingEmbedder(dim=64)
    >>> a, b = e.embed_documents(["the old sailor", "a young sailor"])
    >>> len(a), round(sum(x * x for x in a), 6)
    (64, 1.0)

    :param dim: the vector size; 256 by default.
    :param bigrams: whether pairs of neighbouring words count as features too; ``True`` by default.
    :raises ValueError: if ``dim`` is less than 8.
    """

    def __init__(self, dim: int = 256, *, bigrams: bool = True) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.bigrams = bigrams
        self.name = f"hashing-{dim}{'-bi' if bigrams else ''}"

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages; see :class:`Embedder`.

        :param texts: the passages.
        :return: one unit-length vector per text; a text without words gets a fixed unit vector.
        """
        return [self._embed(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed queries the same way as documents, since hashing needs no prefix.

        :param texts: the queries.
        :return: one unit-length vector per text.
        """
        return [self._embed(text) for text in texts]

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        return number % self.dim, 1.0 if (number >> 63) & 1 else -1.0  # the sign keeps collisions unbiased

    def _embed(self, text: str) -> Vector:
        words = tokenize(text)
        features = list(words)
        if self.bigrams:
            features += [f"{a} {b}" for a, b in pairwise(words)]
        values = [0.0] * self.dim
        for feature in features:
            bucket, sign = self._bucket(feature)
            values[bucket] += sign
        if not any(values):
            values[0] = 1.0
        return round32(normalize(values))
