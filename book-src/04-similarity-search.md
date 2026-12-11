# Chapter 4 — Similarity Search

We have vectors in a table. Now we want the *k* rows nearest to a query vector: **k-nearest-neighbour (k-NN) search**. This chapter builds the simplest correct answer, an exact scan, and plugs it into minidb as an index kind.

## 4.1 The exact scan

Score every row against the query and keep the best *k*. With unit vectors, "score" is the dot product, and `heapq.nlargest` avoids sorting the whole list. `VectorDatabase.nearest` falls back to exactly this when a column has no vector index:

{{code:src/minirag/store.py::VectorDatabase}}

Exact search is *O(n·d)* per query for *n* rows of dimension *d*. For a character bible (hundreds of chunks) that is microseconds. It stays comfortable well into tens of thousands of rows, as [Chapter 6](06-fast-search-hnsw.md) measures.

## 4.2 Making it an index

A scan recomputes everything on every query. A **vector index** keeps the vectors of a column in memory in a shape that is quick to search, and minidb keeps it up to date as rows are inserted, updated and deleted. minidb already has an `Index` protocol and a registry of index kinds, `INDEX_KINDS`; we add two kinds to it. The first, `"flat"`, is exact and simply remembers the unit vectors:

{{code:src/minirag/nearest.py::FlatIndex}}

It inherits the bookkeeping (adding, removing, reporting its size) from a small base class, `VectorIndex`, also in [Appendix B](appendix-b-complete-code.md#srcminiragnearestpy). The one new idea is a **second protocol**, `NearestIndex`: anything with a `search(query, k)` method. `VectorDatabase.nearest` looks for an index on the column that satisfies it, and uses it.

Why a `Database` subclass instead of changing minidb's query planner? The planner understands *equality* and *ranges*. "The k nearest rows" is neither: it is a ranking, with a limit, computed by the index. Teaching the planner about it would be a large change to code that works; a method on a subclass is a small one, and every other feature is inherited.

## 4.3 Trying it

```pycon
>>> from minidb import Column, Text
>>> from minirag.store import VectorDatabase
>>> from minirag.vector_type import VectorType
>>> db = VectorDatabase()
>>> _ = db.create_table("docs", [Column("title", Text()), Column("vec", VectorType(2))])
>>> _ = db.insert("docs", {"title": "east", "vec": (1.0, 0.0)})
>>> _ = db.insert("docs", {"title": "north", "vec": (0.0, 1.0)})
>>> _ = db.insert("docs", {"title": "north-east", "vec": (1.0, 1.0)})
>>> [(h.row["title"], round(h.score, 3)) for h in db.nearest("docs", "vec", (0.9, 0.2), k=3)]
```

With no index, the scan answered. Now add the exact index and ask again; because the rows were already there, minidb fills the index from them:

```pycon
>>> _ = db.table("docs").create_index("docs_vec", ["vec"], kind="flat")
>>> [h.row["title"] for h in db.nearest("docs", "vec", (0.9, 0.2), k=2)]
>>> _ = db.insert("docs", {"title": "south", "vec": (0.0, -1.0)})
>>> [h.row["title"] for h in db.nearest("docs", "vec", (0.0, -0.9), k=1)]
```

The row inserted *after* the index was created is found, so the index is maintained. If a query vector is the zero vector, there is no direction to compare and the result is empty rather than an arbitrary list.

## 4.4 Embeddings in, results out

Combining an embedder with the database gives the first real search. We embed some sentences, store them, and query in words:

```pycon
>>> from minirag.embedders import HashingEmbedder
>>> embedder = HashingEmbedder(256)
>>> sentences = ["Ada keeps the lighthouse burning every night", "Marek bribes the harbour officials", "Ines paints portraits of the drowned"]
>>> db = VectorDatabase()
>>> _ = db.create_table("s", [Column("text", Text()), Column("vec", VectorType(256))])
>>> _ = db.table("s").create_index("s_vec", ["vec"], kind="flat")
>>> for text, vec in zip(sentences, embedder.embed_documents(sentences)):
...     _ = db.insert("s", {"text": text, "vec": vec})
>>> query = embedder.embed_queries(["who bribes officials"])[0]
>>> [(h.row["text"][:20], round(h.score, 2)) for h in db.nearest("s", "vec", query, k=2)]
```

Notice what decides the answer here: shared words. That is the limit of the stand-in embedder, and why [Chapter 5](05-measuring-retrieval.md) insists on *measuring* a retrieval system instead of trusting a good-looking example.

## Questions and exercises

1. Why do we normalize the stored vectors and the query, and what does the zero-vector rule protect against?
2. A `flat` index holds the vectors in a plain list, and `remove` has to find the entry. How would you make `remove` *O(1)*? What does that cost?
3. What would break if `VectorDatabase.nearest` returned the live row dictionaries instead of copies?
4. *Extend:* add a `min_score` argument to `nearest` that drops hits below a similarity threshold. When is a threshold a better stopping rule than a fixed *k*?
5. *Measure it:* time `nearest` over 1,000, 5,000 and 20,000 random 64-dimension vectors with and without the flat index. Is the index faster than the scan? Explain.

Answers: [Appendix C, Chapter 4](appendix-c-answers.md#chapter-4).
