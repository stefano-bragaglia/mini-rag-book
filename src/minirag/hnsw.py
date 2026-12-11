"""Build a Hierarchical Navigable Small World graph: approximate nearest-neighbour search in a few hops."""

import heapq
import math
import random
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import override

from minirag.nearest import VectorIndex
from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Iterable

    from minirag.vectors import Vector

type Candidate = tuple[float, int]  # (distance, rowid)


class HnswIndex(VectorIndex):
    """Search a layered proximity graph, after Malkov and Yashunin's HNSW.

    Every vector is a node. Upper layers hold few nodes and long hops; layer 0 holds all of
    them. A search drops from the top layer, greedily walking towards the query, then
    explores a small neighbourhood on layer 0. It is *approximate*: it may miss a true neighbour.

    Distances are ``1 - cosine``. The random level of each node comes from a seeded generator,
    so the same insertions always build the same graph.

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored.
    :param m: how many neighbours a node keeps on upper layers (twice as many on layer 0).
    :param ef_construction: how wide the search is while inserting; larger builds a better graph, slower.
    :param ef_search: how wide the search is when querying; larger is more accurate, slower.
    :param seed: the seed of the level generator.
    """

    kind: ClassVar[str] = "hnsw"

    def __init__(
        self,
        name: str,
        columns: Iterable[str],
        *,
        unique: bool = False,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        super().__init__(name, columns, unique=unique)
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._rng = random.Random(seed)  # noqa: S311 - not for security
        self._level_scale = 1 / math.log(m)
        self._links: list[dict[int, list[int]]] = []
        self._levels: dict[int, int] = {}
        self._entry: int | None = None

    def search(self, query: Vector, k: int, ef: int | None = None) -> list[tuple[int, float]]:
        """Return approximately the ``k`` stored vectors most similar to ``query``.

        :param query: the query vector.
        :param k: how many rows to return.
        :param ef: the search width; ``None`` (the default) uses ``ef_search``. It is at least ``k``.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        if self._entry is None or not any(query):
            return []
        unit = normalize(query)
        entry = self._descend(unit, self._entry, down_to=1)
        found = self._search_layer(unit, [entry], max(ef or self.ef_search, k), 0)
        return [(rowid, 1.0 - distance) for distance, rowid in found[:k]]

    def _cap(self, layer: int) -> int:
        return 2 * self.m if layer == 0 else self.m

    def _connect(self, node: int, new: int, layer: int) -> None:
        """Link ``node`` to ``new``, dropping its farthest link if it has too many."""
        neighbours = self._links[layer][node]
        neighbours.append(new)
        if len(neighbours) > self._cap(layer):
            neighbours.sort(key=lambda other: self._distance(self._vectors[node], other))
            del neighbours[self._cap(layer) :]

    def _consider(self, query: Vector, node: int, candidates: list[Candidate], best: list[Candidate], ef: int) -> None:
        distance = 1.0 - dot(query, self._vectors[node])
        if len(best) < ef or distance < -best[0][0]:
            heapq.heappush(candidates, (distance, node))
            heapq.heappush(best, (-distance, node))
            if len(best) > ef:
                heapq.heappop(best)

    @override
    def _delete(self, rowid: int) -> None:
        for layer in range(self._levels.pop(rowid) + 1):
            del self._links[layer][rowid]
            for neighbours in self._links[layer].values():  # links are one-way: scan for incoming ones
                if rowid in neighbours:
                    neighbours.remove(rowid)
        if self._entry == rowid:
            self._entry = max(self._levels, key=self._levels.__getitem__, default=None)

    def _descend(self, query: Vector, entry: int, *, down_to: int) -> int:
        """Walk greedily from the top layer to ``down_to``, returning the closest node found."""
        top = self._levels[entry]
        for layer in range(top, down_to - 1, -1):
            entry = self._search_layer(query, [entry], 1, layer)[0][1]
        return entry

    def _distance(self, query: Vector, node: int) -> float:
        return 1.0 - dot(query, self._vectors[node])

    @override
    def _insert(self, rowid: int) -> None:
        level = int(-math.log(1.0 - self._rng.random()) * self._level_scale)
        while len(self._links) <= level:
            self._links.append({})
        self._levels[rowid] = level
        for layer in range(level + 1):
            self._links[layer][rowid] = []
        if self._entry is None:
            self._entry = rowid
            return
        self._wire(rowid, level)
        if level > self._levels[self._entry]:
            self._entry = rowid

    def _search_layer(self, query: Vector, entries: list[int], ef: int, layer: int) -> list[Candidate]:
        """Explore one layer from ``entries``, returning up to ``ef`` closest ``(distance, rowid)``, nearest first."""
        visited = set(entries)
        candidates = [(self._distance(query, e), e) for e in entries]
        heapq.heapify(candidates)
        best = [(-d, e) for d, e in candidates]
        heapq.heapify(best)
        while candidates:
            distance, node = heapq.heappop(candidates)
            if len(best) >= ef and distance > -best[0][0]:
                break
            for neighbour in self._links[layer][node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    self._consider(query, neighbour, candidates, best, ef)
        return sorted((-negated, node) for negated, node in best)

    def _wire(self, rowid: int, level: int) -> None:
        """Connect a new node to its nearest neighbours on every layer it lives on."""
        vector = self._vectors[rowid]
        assert self._entry is not None
        top = self._levels[self._entry]
        entry = self._entry
        for layer in range(top, level, -1):
            entry = self._search_layer(vector, [entry], 1, layer)[0][1]
        entries = [entry]
        for layer in range(min(top, level), -1, -1):
            found = [(d, n) for d, n in self._search_layer(vector, entries, self.ef_construction, layer) if n != rowid]
            self._links[layer][rowid] = [n for _, n in found[: self._cap(layer)]]
            for _, neighbour in found[: self._cap(layer)]:
                self._connect(neighbour, rowid, layer)
            entries = [n for _, n in found] or entries
