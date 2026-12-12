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

{{code:src/minirag/hnsw.py::HnswIndex}}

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
```

A vector is its own nearest neighbour, with similarity 1.

## 6.3 Does it pay off?

The paper reports logarithmic query cost, and for millions of vectors in compiled code that holds. For a *small* collection in *pure Python*, the answer is less flattering, and a book that recommended HNSW without saying so would be selling you something. The benchmark below builds both indexes over 3,000 random 64-dimension vectors and compares them, at several settings of `ef_search`, against the exact answer (recall@10 is the fraction of the true ten nearest neighbours that the approximate index returns):

{{out:hnsw_benchmark}}

Reading the table:

* **Building costs.** The flat index took 0.01 s; HNSW took about 9 s, because every insert is a graph search.
* **Speed against recall is a dial.** `ef=10` is 2.9 times faster than exact search but finds only 61% of the true neighbours; `ef=50` finds 95% in the *same* time as the exact scan; `ef=200` finds all of them and is *twice as slow*.
* **At this size, exact search wins.** Python's `math.sumprod` does the 3,000 dot products in about 2 ms, and a graph walk in interpreted Python cannot beat that until the collection is far larger.

These numbers come from a Linux sandbox with two cores, not an M-series Mac, so absolute times will differ; the *shape* will not. The honest rule, and the default of this project's code, is:

> Use the exact index until a query is measurably too slow. HNSW is in this book so that you understand how ANN works and can see where it stops being optional, not because a few hundred chunks need it.

Note that the character bible's default index is `"hnsw"` for demonstration, and [Chapter 14](14-the-character-bible.md) shows the `index_kind="flat"` switch.

## 6.4 Where pure Python runs out: numpy

For 20,000 vectors of 384 numbers, one query is 20,000 dot products. In pure Python that is about 154 ms; with numpy, one matrix-vector product, about 1.8 ms:

{{out:numpy_vs_python}}

That 84-fold difference is why serious vector stores use compiled code. We kept the core pure Python for two reasons: the book is about *how it works*, and a desktop app stays small without numpy ([Chapter 14](14-the-character-bible.md)). The vector functions sit behind a handful of names in `vectors.py`, so swapping in numpy later is a local change. The script that measured this, `examples/numpy_vs_python.py`, is in [Appendix B](appendix-b-complete-code.md#examplesnumpy_vs_pythonpy).

## Questions and exercises

1. In HNSW, why are vectors assigned to layers with *exponentially decaying* probability rather than uniformly?
2. What happens to recall if `ef_search` is smaller than `k`? Check the code.
3. Why is the graph built from a seeded random generator, and what would go wrong for benchmarks without the seed?
4. *Extend:* add an `ef_search` argument to the `"hnsw"` index kind through `create_index` options, instead of a constructor default. What does minidb's registry need to know?
5. *Measure it:* run `examples/hnsw_benchmark.py` with 10,000 vectors. Where is the crossover at which HNSW at 95% recall beats exact search? Report your machine.
6. *Research:* read the abstract of the HNSW paper ([Malkov 2018](references.md#malkov2018)). Which of its two ingredients (layers, or the neighbour-selection heuristic) matters more on clustered data, according to the authors?

Answers: [Appendix C, Chapter 6](appendix-c-answers.md#chapter-6).
