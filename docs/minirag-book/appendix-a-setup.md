[🏠 Contents](index.md) · [← Previous: Chapter 14 — The Character Bible](14-the-character-bible.md)

# Appendix A — Setup

## A.1 The project

```text
$ git clone https://github.com/stefano-bragaglia/mini-rag-book.git
$ cd mini-rag-book
$ uv python install 3.14
$ uv sync
$ uv run python -m examples.run_tests
```

Until `minidb-book` 0.2.0 is published on PyPI, the project expects the minidb repository as a *sibling* folder named `mini-db-book` (see `[tool.uv.sources]` in `pyproject.toml`). Delete that table once 0.2.0 is on PyPI.

Everything in Chapters 1–14 shown as a recorded session runs with this install: no model, no network.

## A.2 The MLX extras (Apple Silicon)

```text
$ uv sync --extra mlx
$ uv run python
>>> from minirag.factory import make_embedder
>>> from minirag.vectors import cosine
>>> e = make_embedder("mlx")   # mlx-community/all-MiniLM-L6-v2-4bit
>>> a, b, c = e.embed_documents(["the old sailor drowned", "an elderly mariner lost his life", "the bakery opens at six"])
>>> e.dim, round(cosine(a, b), 2), round(cosine(a, c), 2)
```

You should see `384`, a high number for the paraphrase pair and a low one for the unrelated pair. If the library has changed its interface, `MlxEmbedder._encode` in `mlx_backend.py` is the one place to adjust.

## A.3 A local language model

```text
$ uv run mlx_lm.server --model mlx-community/Qwen3-4B-4bit
$ uv run minirag ask ./cast "Who keeps the lighthouse?" --embedder mlx
```

## A.4 Re-running the measurements

```text
$ uv run python -m examples.compare_retrieval          # Chapters 5, 8, 12
$ uv run python -m examples.hnsw_benchmark             # Chapter 6
$ uv run python -m examples.numpy_vs_python            # Chapter 6 (needs numpy)
$ uv run minirag eval ./cast --embedder mlx            # your real model, on the demo set
```

## A.5 Quality gates

```text
$ uv run ruff format --check src tests examples
$ uv run ruff check src tests examples
$ uv run pyrefly check
$ uv run coverage run -m examples.run_tests && uv run coverage report
```

## A.6 Building this book

```text
$ uv run python tools/build_book.py     # expands listings, records sessions
$ uv run python tools/check_book.py     # re-runs sessions, checks links and diagrams
```

---

[🏠 Contents](index.md) · [Next: Appendix B — The Complete Code →](appendix-b-complete-code.md)
