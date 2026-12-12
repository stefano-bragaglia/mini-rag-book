[🏠 Contents](index.md) · [← Previous: Chapter 5 — Measuring Retrieval](05-measuring-retrieval.md)

# Chapter 6 — Fast Search: HNSW

Exact search compares the query with every vector. When there are millions of vectors that is too slow, and the standard answer is **approximate nearest-neighbour (ANN)** search: trade a little accuracy for a lot of speed. This chapter implements the most widely used ANN method, HNSW ([Malkov 2018](references.md#malkov2018)), and then measures honestly whether you need it.

## 6.1 The idea

Imagine a road network on which every town is connected to a few near neighbours. To find the town nearest a point, start anywhere and keep moving to the neighbour closest to the target, until no neighbour is closer. This **greedy graph walk** is fast but can get stuck in a local dead end. HNSW (Hierarchical Navigable Small World) fixes this in two ways:

* **Layers.** Every vector lives in layer 0. A random few also live in layer 1, fewer in layer 2, and so on, with exponentially decaying probability. A search starts at the sparse top layer, which has long links and covers the space in big steps, and descends: each layer's result is the entry point for the layer below. Like a motorway, then a main road, then streets.
* **A beam of candidates.** At layer 0 the search does not follow a single path but keeps the `ef` best candidates found so far and expands the closest unexplored one, until none can improve the set.

The knobs and what they trade:

| Parameter | Meaning | More means |
|---|---|---|
| `m` | links kept per vector | better recall, more memory, slower build |
| `ef_construction` | beam width when inserting | better graph quality, slower build |
| `ef_search` | beam width when querying | better recall, slower query |

## 6.2 The implementation

The class below inserts, deletes and searches. Deletion really removes a vector (and repairs its neighbours' links) instead of marking it; a character bible rewrites chunks constantly, so tombstones would pile up.

```python
# src/minirag/hnsw.py (HnswIndex)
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
```

It plugs into minidb exactly as the flat index did, under the kind name `"hnsw"`, and is seeded so that two builds of the same data give the same graph (important for reproducible benchmarks):

```pycon
>>> import random
>>> from minidb import Column, Text
>>> from minirag.store import VectorDatabase
>>> from minirag.vector_type import VectorType
>>> from minirag.vectors import normalize
>>> rng = random.Random(1)
>>> db = VectorDatabase()
>>> _ = db.create_table("p", [Column("n", Text()), Column("vec", VectorType(8))])
>>> _ = db.table("p").create_index("p_vec", ["vec"], kind="hnsw")
>>> points = [normalize([rng.gauss(0, 1) for _ in range(8)]) for _ in range(200)]
>>> for number, point in enumerate(points):
...     _ = db.insert("p", {"n": str(number), "vec": point})
>>> best = db.nearest("p", "vec", points[17], k=3)
>>> [h.row["n"] for h in best][0], round(best[0].score, 3)
('17', 1.0)
```

A vector is its own nearest neighbour, with similarity 1.

## 6.3 Does it pay off?

The paper reports logarithmic query cost, and for millions of vectors in compiled code that holds. For a *small* collection in *pure Python*, the answer is less flattering, and a book that recommended HNSW without saying so would be selling you something. The benchmark below builds both indexes over 3,000 random 64-dimension vectors and compares them, at several settings of `ef_search`, against the exact answer (recall@10 is the fraction of the true ten nearest neighbours that the approximate index returns):

```text
build flat  3000 x 64:   0.01 s
build hnsw  3000 x 64:   9.02 s
query flat :    2.29 ms, recall@10 = 1.000
query hnsw :    0.80 ms, recall@10 = 0.610  (ef=10, 2.9x faster)
query hnsw :    1.21 ms, recall@10 = 0.806  (ef=20, 1.9x faster)
query hnsw :    2.21 ms, recall@10 = 0.954  (ef=50, 1.0x faster)
query hnsw :    4.88 ms, recall@10 = 1.000  (ef=200, 0.5x faster)
```

Reading the table:

* **Building costs.** The flat index took 0.01 s; HNSW took about 9 s, because every insert is a graph search.
* **Speed against recall is a dial.** `ef=10` is 2.9 times faster than exact search but finds only 61% of the true neighbours; `ef=50` finds 95% in the *same* time as the exact scan; `ef=200` finds all of them and is *twice as slow*.
* **At this size, exact search wins.** Python's `math.sumprod` does the 3,000 dot products in about 2 ms, and a graph walk in interpreted Python cannot beat that until the collection is far larger.

These numbers come from a Linux sandbox with two cores, not an M-series Mac, so absolute times will differ; the *shape* will not. The honest rule, and the default of this project's code, is:

> Use the exact index until a query is measurably too slow. HNSW is in this book so that you understand how ANN works and can see where it stops being optional, not because a few hundred chunks need it.

Note that the character bible's default index is `"hnsw"` for demonstration, and [Chapter 14](14-the-character-bible.md) shows the `index_kind="flat"` switch.

## 6.4 Where pure Python runs out: numpy

For 20,000 vectors of 384 numbers, one query is 20,000 dot products. In pure Python that is about 154 ms; with numpy, one matrix-vector product, about 1.8 ms:

```text
Downloading numpy (15.0MiB)
 Downloaded numpy
Installed 1 package in 7ms
pure Python (math.sumprod):    153.7 ms for 20000 x 384
numpy (matrix @ vector)   :      1.8 ms  (84x faster)
largest difference between the two: 0.0000
```

That 84-fold difference is why serious vector stores use compiled code. We kept the core pure Python for two reasons: the book is about *how it works*, and a desktop app stays small without numpy ([Chapter 14](14-the-character-bible.md)). The vector functions sit behind a handful of names in `vectors.py`, so swapping in numpy later is a local change. The script that measured this, `examples/numpy_vs_python.py`, is in [Appendix B](appendix-b-complete-code.md#examplesnumpy_vs_pythonpy).

## Questions and exercises

1. In HNSW, why are vectors assigned to layers with *exponentially decaying* probability rather than uniformly?
2. What happens to recall if `ef_search` is smaller than `k`? Check the code.
3. Why is the graph built from a seeded random generator, and what would go wrong for benchmarks without the seed?
4. *Extend:* add an `ef_search` argument to the `"hnsw"` index kind through `create_index` options, instead of a constructor default. What does minidb's registry need to know?
5. *Measure it:* run `examples/hnsw_benchmark.py` with 10,000 vectors. Where is the crossover at which HNSW at 95% recall beats exact search? Report your machine.
6. *Research:* read the abstract of the HNSW paper ([Malkov 2018](references.md#malkov2018)). Which of its two ingredients (layers, or the neighbour-selection heuristic) matters more on clustered data, according to the authors?

Answers: [Appendix C, Chapter 6](appendix-c-answers.md#chapter-6).

---

[🏠 Contents](index.md) · [Next: Chapter 7 — What Embeddings Are For →](07-using-embeddings.md)
