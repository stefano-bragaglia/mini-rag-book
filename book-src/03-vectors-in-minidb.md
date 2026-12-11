# Chapter 3 — Vectors in minidb

We want embeddings to live in a database table next to the text they describe, be saved and recovered like any other column, and be searchable. This chapter adds the first piece: a **column type** for vectors. [Chapter 4](04-similarity-search.md) adds search.

## 3.1 What we rely on

minidb is the small relational database of the companion book. Version 0.2.0 made two changes for this project, both described in [§3.8 of its book](https://github.com/stefano-bragaglia/mini-db-book/blob/main/docs/minidb-book/03-types-and-normalization.md):

* The `Value` alias, which names every Python type a column may hold, now includes `bytes` and `tuple[float, ...]`.
* A `Blob` column type stores binary data (we use it for portrait images in [Chapter 14](14-the-character-bible.md)).

From minidb's design we use four things:

| minidb feature | What we do with it |
|---|---|
| `Type` subclasses (`coerce`, `validate`, `to_primitive`, `from_primitive`) | `VectorType` |
| `Table.create_index(kind=...)` with the public registry `INDEX_KINDS` | `"flat"` and `"hnsw"` ([Chapters 4](04-similarity-search.md) and [6](06-fast-search-hnsw.md)) |
| Foreign keys with `on_delete="cascade"` | deleting a character deletes its chunks ([Ch. 14](14-the-character-bible.md)) |
| Write-ahead log and snapshots (`Storage`) | persistence of vectors, unchanged |

Nothing in minidb needed to be modified beyond the 0.2.0 release.

## 3.2 How a vector is stored

A dense 384-number vector written as JSON text takes roughly 7 to 8 KB, because every float is printed with up to 17 digits (the sparse vector in the session below is shorter, since most of its entries print as `0.0`). The same vector as 384 four-byte floats takes 1,536 bytes, and 2,048 characters once Base64 encoded for a text-only format. That is the encoding we use. Embedding models do not need more than 32-bit precision, so every vector is rounded to **float32** when it enters the database. That makes the value stored, read back and compared always the *same* tuple: the `0.1` of §3.4 is stored as `0.10000000149011612` from the start, and is that after a restart too.

```pycon
>>> import json
>>> from minirag.embedders import HashingEmbedder
>>> from minirag.vectors import encode, decode, round32, pack
>>> v = HashingEmbedder(384).embed_documents(["Ada keeps the light burning"])[0]
>>> len(json.dumps(list(v)))
>>> len(pack(v)), len(encode(v))
>>> decode(encode(v)) == v
```

The last line says that vectors, being already rounded to float32, round-trip exactly.

## 3.3 The `Vector` type

A minidb type has four jobs. `coerce` turns acceptable input into the canonical value; `validate` checks that a value is canonical and legal; `to_primitive` and `from_primitive` convert to and from what a file format can hold. For vectors:

{{code:src/minirag/vector_type.py::VectorType}}

* The canonical value is a **tuple of floats**: immutable and hashable, so it can also serve as an index key.
* `dim` is part of the type, so a column declared `VectorType(384)` refuses a 768-number vector, and `repr(type)` (which minidb includes in the schema fingerprint) changes if you change the embedder. Opening a database written with a different dimension fails loudly instead of returning nonsense.
* NaN and infinity are refused, as for `Real`.

```pycon
>>> from minidb import Column, Database, Text
>>> from minirag.vector_type import VectorType
>>> column = Column("vec", VectorType(3))
>>> column.prepare([1, 2, 3])
>>> column.prepare([1, 2])
>>> column.prepare("abc")
```

## 3.4 Surviving a restart

Because `to_primitive` produces Base64 text, the existing write-ahead log and snapshot machinery stores vectors without any change. A short session creates a table, saves it, closes the database and reads it back:

```pycon
>>> import tempfile
>>> from minidb import Storage
>>> folder = tempfile.mkdtemp()
>>> def open_db():
...     db = Database()
...     _ = db.create_table("notes", [Column("title", Text()), Column("vec", VectorType(3))])
...     db.attach(Storage(folder, sync=False))
...     return db
>>> db = open_db()
>>> _ = db.insert("notes", {"title": "first", "vec": [0.1, 0.2, 0.3]})
>>> db.checkpoint()
>>> _ = db.insert("notes", {"title": "second", "vec": (1, 0, 0)})
>>> db.close()
>>> [(r["title"], r["vec"]) for r in open_db().select("notes")]
```

The first row came back from the snapshot and the second from the log; both have the float32-rounded values. That is all persistence takes.

## 3.5 Where this leads

A column of vectors is only storage. To *use* it we need to find the rows closest to a query vector, which a relational index cannot do: a hash index answers "equal to", a B-tree answers "between", and neither knows what "nearby in 384 dimensions" means. [Chapter 4](04-similarity-search.md) adds an index for that.

## Questions and exercises

1. Why is float32 enough for embeddings, and what would you lose by storing float16 or 8-bit integers? What would you gain?
2. `VectorType.validate` is separate from `coerce`. Which of the two rejects a vector of the wrong length? Which rejects the string `"abc"`? Why does minidb split the jobs?
3. The snapshot stores each vector as Base64 text. Compute the size of one snapshot row for a 384-dimension vector, and compare with JSON numbers (use the session in §3.2).
4. *Extend:* add a `Vector` method to `minidb`-free code that returns the number of bytes a table of `n` vectors of dimension `d` occupies in memory as Python tuples (hint: `sys.getsizeof`) and compare it with `n * d * 4`. What does the answer say about keeping a million vectors in Python tuples?
5. *Research:* the paper behind the contrastive loss ([van den Oord 2018](references.md#vandenoord2018)) shows that minimizing InfoNCE maximizes a lower bound on mutual information. In one sentence of your own, why does that make the vectors useful for similarity?

Answers: [Appendix C, Chapter 3](appendix-c-answers.md#chapter-3).
