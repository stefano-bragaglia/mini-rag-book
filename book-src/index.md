# Mini RAG: Embeddings and Retrieval-Augmented Generation, Built from Scratch

*A hands-on companion to* Build Your Own Relational Database in Python.

Version 0.5.8. Code: GPL-3.0-or-later. Text: CC BY 4.0 (see [Licenses](#licenses)).

<p align="center"><img src="images/mini-rag.gif" alt="mini-rag: a rag doll climbing a vector arrow towards a stack of database discs" width="480"></p>

## Contents

**Part I — Embeddings, vectors and search**

1. [What an Embedding Is](01-what-is-an-embedding.md) — vectors, cosine, the project
2. [Making Embeddings](02-making-embeddings.md) — methods, what we chose, the MLX box
3. [Vectors in minidb](03-vectors-in-minidb.md) — a column type, float32, persistence
4. [Similarity Search](04-similarity-search.md) — exact k-NN as a minidb index
5. [Measuring Retrieval](05-measuring-retrieval.md) — metrics, golden sets, **building benchmarks**
6. [Fast Search: HNSW](06-fast-search-hnsw.md) — approximate search, and whether you need it

**Part II — Using embeddings, and RAG**

7. [What Embeddings Are For](07-using-embeddings.md) — similar, duplicates, maps
8. [Chunking and Hybrid Search](08-chunking-and-hybrid-search.md) — chunks, BM25, fusion
9. [Local Language Models](09-local-llms.md) — mlx-lm and a small client
10. [The RAG Pipeline](10-rag-pipeline.md) — retrieve, prompt, cite
11. [Measuring RAG](11-measuring-rag.md) — faithfulness, citations, abstention
12. [Tuning and Fine-Tuning](12-tuning.md) — sweeps, noise, mlx-embeddings-lora

**Part III — The application**

13. [The Vault](13-the-vault.md) — a folder of Markdown as the source of truth
14. [The Character Bible](14-the-character-bible.md) — sync, search, check, CLI
15. [The Desktop App](15-the-desktop-app.md) — a PySide6 window over a tested model

**Appendices**

* [A — Setup](appendix-a-setup.md)
* [B — The Complete Code](appendix-b-complete-code.md)
* [C — Answers to the Questions and Exercises](appendix-c-answers.md)
* [References](references.md)

## About this book

This book teaches how to create embeddings, store and search them, build a RAG system on them, and above all how to *measure* and tune each part. It builds one small, complete system: the search, consistency and question-answering core of a **Character Bible**, the notebook in which a novelist using the Snowflake method keeps the cast of a story. The database underneath is [minidb](https://github.com/stefano-bragaglia/mini-db-book), built in the companion book.

**Reader.** An experienced Python developer; no prior knowledge of machine learning is assumed.

**Defaults used** (nothing was specified, so these were chosen and are recorded here):

| Setting | Value |
|---|---|
| Language | Python 3.14 |
| Dependencies | `minidb-book`, PySide6 for the window, and MLX in the variant for the machine (platform markers; Metal on Apple Silicon, CPU on Linux). The core itself uses only the standard library |
| Vector arithmetic | pure Python first; numpy shown as a measurement (Ch. 6) |
| Linting, typing | ruff `select = ["ALL"]` (as in minidb-book), pyrefly strict, line length 120, complexity ≤ 5 |
| Size | 15 chapters, 3 appendices, about 3,100 lines of source and 900 of tests and examples |

## Scope

**In:** embedding methods and a common interface; a vector column and exact and HNSW indexes in minidb; retrieval and RAG metrics; building benchmarks; chunking, BM25 and hybrid search; a local LLM client; a cited RAG pipeline; fine-tuning with `mlx-embeddings-lora`; a Markdown vault; a CLI.

**Deliberately left out, and why:**

| Left out | Why |
|---|---|
| Hosted embedding and LLM APIs | the design is local-first; the `Embedder` and `ChatModel` protocols make adding one a few lines |
| Image embeddings | a second model family; the portraits are stored as `Blob`s and left for later |
| Following renames by `id` | later; see [§14.6](14-the-character-bible.md#146-what-is-not-here) |
| numpy in the core | keeps the app small; the cost is measured ([§6.4](06-fast-search-hnsw.md#64-where-pure-python-runs-out-numpy)) |
| Re-ranking with cross-encoders, query rewriting, agents | useful, and each a chapter of its own |

**What could not be verified, stated plainly.** The book was written on Linux without Apple Silicon, and the window was tested there (offscreen), not on macOS or Windows. The code that calls `mlx-embeddings`, `mlx-lm` and `mlx-embeddings-lora` follows their documentation and was not run; everything else (the tests, every recorded session and every number in the book) was. Where this matters the text says so in a box, and [Appendix A](appendix-a-setup.md) gives the one-line checks to run.

**A deviation from the usual shape of such books.** The code listings show the *final* files, not a snapshot per chapter. The project grows across chapters, but each chapter's code depends on the whole package, so the listings are included by symbol from the real files and [Appendix B](appendix-b-complete-code.md) holds everything.

## Map of the chapters

```mermaid
flowchart TD
    C1[1 Embedding] --> C2[2 Making]
    C1 --> C3[3 Vectors in minidb]
    C3 --> C4[4 Similarity search]
    C4 --> C5[5 Measuring retrieval]
    C4 --> C6[6 HNSW]
    C2 --> C7[7 Uses]
    C4 --> C7
    C5 --> C8[8 Chunking and hybrid]
    C7 --> C8
    C8 --> C9[9 Local LLMs]
    C9 --> C10[10 RAG pipeline]
    C10 --> C11[11 Measuring RAG]
    C5 --> C12[12 Tuning]
    C11 --> C12
    C8 --> C13[13 The vault]
    C13 --> C14[14 Character Bible]
    C10 --> C14
    C12 --> C14
    C14 --> C15[15 Desktop App]
```

## How the book is verified

Listings are included from the real source files by `tools/build_book.py`; every `pycon` session is *run* by that script, which records the output; `tools/check_book.py` re-runs the sessions as doctests, resolves every link and anchor, and checks every diagram. Every performance figure is the output of a script in `examples/`, saved in `docs/minirag-book/outputs/`, from a two-core Linux sandbox: expect different absolute times on your machine.

<a id="licenses"></a>
## Licenses

* The **code** (everything in `src/`, `tests/`, `examples/`, `tools/`, and the code listings in this book) is **GPL-3.0-or-later**. This is not a preference: the project depends on `mlx-embeddings`, which is GPL v3, and `mlx-embeddings-lora`, built on it. The *sibling* project minidb-book stays MIT; a GPL project may depend on MIT code.
* The **book text** is **CC BY 4.0**, as in the companion book. Code listings inside the text are covered by the GPL.
* The MLX packages are regular dependencies where they exist, and the project is GPL anyway.

*Not legal advice; if licensing matters to you, read the texts of the licences.*

---

[Next: Chapter 1 — What an Embedding Is →](01-what-is-an-embedding.md)
