"""Define vector indexes for minidb: the exact flat index and the shared machinery."""

import heapq
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Protocol

from minidb.index import KeyedIndex

from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from minidb.index import Index
    from minidb.values import Value

    from minirag.vectors import Vector


class NearestIndex(Protocol):
    """Describe an index that can find the stored vectors most similar to a query."""

    def search(self, query: Vector, k: int) -> list[tuple[int, float]]:
        """Return the ``k`` most similar rows.

        :param query: the query vector.
        :param k: how many rows to return.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        ...


def is_nearest(index: Index) -> bool:
    """Tell whether ``index`` can answer nearest-neighbour searches.

    :param index: any minidb index.
    :return: ``True`` if it has a ``search`` method.
    """
    return callable(getattr(index, "search", None))


class VectorIndex(KeyedIndex):
    """Hold the unit vectors of one column, keyed by rowid; the base of both vector indexes.

    Vectors are normalized on the way in, so the dot product of two stored
    vectors is their cosine. A row whose vector is all zeros is not indexed.

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored: two rows may hold the same vector.
    :raises ValueError: if more than one column is given.
    """

    kind: ClassVar[str] = "vector"

    def __init__(self, name: str, columns: Iterable[str], *, unique: bool = False) -> None:
        super().__init__(name, columns, unique=unique)
        if len(self.columns) != 1:
            raise ValueError("a vector index covers exactly one column")
        self._vectors: dict[int, Vector] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def add(self, rowid: int, row: Mapping[str, Value | None]) -> None:
        """Record that ``rowid`` holds ``row``.

        :param rowid: the row's rowid.
        :param row: the row's values.
        """
        key = self.key_of(row)
        vector = key[0] if key else None
        if isinstance(vector, tuple) and any(vector):
            self._vectors[rowid] = normalize(vector)
            self._insert(rowid)

    def distinct_keys(self) -> int:
        """Return the number of different vectors in the index.

        :return: the count.
        """
        return len(set(self._vectors.values()))

    def lookup(self, key: tuple[Value | None, ...]) -> set[int]:
        """Return the rowids whose vector is exactly ``key``'s (up to scaling).

        :param key: a one-element key holding a vector.
        :return: a new set.
        """
        vector = key[0]
        if not isinstance(vector, tuple) or not any(vector):
            return set()
        unit = normalize(vector)
        return {rowid for rowid, v in self._vectors.items() if v == unit}

    def remove(self, rowid: int, row: Mapping[str, Value | None]) -> None:  # noqa: ARG002
        """Forget that ``rowid`` holds ``row``.

        :param rowid: the row's rowid.
        :param row: the values the row had; unused, since the index knows its own vectors.
        """
        if rowid in self._vectors:
            self._delete(rowid)
            del self._vectors[rowid]

    def _delete(self, rowid: int) -> None:
        """Do the structure-specific part of a removal; the base class has nothing to do."""

    def _insert(self, rowid: int) -> None:
        """Do the structure-specific part of an insertion; the base class has nothing to do."""


class FlatIndex(VectorIndex):
    """Search by comparing the query with every stored vector: exact, and fine for thousands of rows.

    >>> index = FlatIndex("by_vec", ["vec"])
    >>> index.add(1, {"vec": (1.0, 0.0)})
    >>> index.add(2, {"vec": (0.0, 1.0)})
    >>> index.search((0.9, 0.1), k=1)[0][0]
    1

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored.
    """

    kind: ClassVar[str] = "flat"

    def search(self, query: Vector, k: int) -> list[tuple[int, float]]:
        """Return the ``k`` stored vectors most similar to ``query``, by exact comparison.

        :param query: the query vector (any length-matching, non-zero vector).
        :param k: how many rows to return.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        if not any(query):
            return []
        unit = normalize(query)
        scored = ((dot(unit, vector), rowid) for rowid, vector in self._vectors.items())
        return [(rowid, score) for score, rowid in heapq.nlargest(k, scored)]
