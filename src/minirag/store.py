"""Extend minidb with nearest-neighbour search: register the vector indexes and add ``nearest()``."""

import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minidb.database import Database
from minidb.table import INDEX_KINDS

from minirag.hnsw import HnswIndex
from minirag.nearest import FlatIndex
from minirag.nearest import is_nearest
from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from minidb.values import Row

    from minirag.vectors import Vector

INDEX_KINDS["flat"] = FlatIndex
INDEX_KINDS["hnsw"] = HnswIndex


@dataclass(frozen=True)
class Hit:
    """Hold one search result.

    :param rowid: the row's rowid.
    :param row: a copy of the row.
    :param score: the cosine similarity to the query, between -1 and 1.
    """

    rowid: int
    row: Row
    score: float


class VectorDatabase(Database):
    """Add similarity search to a minidb :class:`~minidb.database.Database`.

    Everything else (tables, constraints, transactions, persistence) is inherited unchanged.

    >>> from minidb.schema import Column
    >>> from minidb.types import Text
    >>> from minirag.vector_type import VectorType
    >>> db = VectorDatabase()
    >>> _ = db.create_table("docs", [Column("title", Text()), Column("vec", VectorType(2))])
    >>> _ = db.table("docs").create_index("docs_vec", ["vec"], kind="flat")
    >>> _ = db.insert("docs", {"title": "east", "vec": (1.0, 0.0)})
    >>> _ = db.insert("docs", {"title": "north", "vec": (0.0, 1.0)})
    >>> db.nearest("docs", "vec", (0.9, 0.2), k=1)[0].row["title"]
    'east'
    """

    def nearest(self, table: str, column: str, query: Vector, k: int = 5) -> list[Hit]:
        """Return the ``k`` rows whose ``column`` vector is most similar to ``query``.

        Uses a vector index on the column if there is one (``"flat"`` is exact, ``"hnsw"`` is
        approximate), and otherwise compares with every row.

        :param table: the table's name.
        :param column: the vector column.
        :param query: the query vector.
        :param k: how many rows to return; 5 by default.
        :return: the hits, most similar first.
        :raises SchemaError: if the table or column does not exist.
        """
        with self.reading():
            t = self.table(table)
            t.schema.column(column)
            index = next((i for i in t.indexes.values() if i.columns == (column,) and is_nearest(i)), None)
            ranked = index.search(query, k) if index else self._scan(table, column, query, k)  # type: ignore[attr-defined]
            return [Hit(rowid, dict(t.rows[rowid]), score) for rowid, score in ranked]

    def _scan(self, table: str, column: str, query: Vector, k: int) -> list[tuple[int, float]]:
        if not any(query):
            return []
        unit = normalize(query)
        rows = self.table(table).rows
        scored = (
            (dot(unit, normalize(v)), rowid)
            for rowid, row in rows.items()
            if isinstance(v := row[column], tuple) and any(v)
        )
        return [(rowid, score) for score, rowid in heapq.nlargest(k, scored)]
