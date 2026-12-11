<p align="center">
  <img src="https://raw.githubusercontent.com/stefano-bragaglia/mini-rag-book/main/docs/minirag-book/images/mini-rag.gif" alt="mini-rag" width="480">
</p>

<h1 align="center">mini-rag</h1>

<p align="center"><em>Embeddings, vector search and RAG, built from scratch on top of minidb, and measured at every step.</em></p>

<p align="center">
  <a href="https://github.com/stefano-bragaglia/mini-rag-book/actions/workflows/ci.yml"><img src="https://github.com/stefano-bragaglia/mini-rag-book/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/stefano-bragaglia/mini-rag-book/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue" alt="License: GPL-3.0-or-later"></a>
  <a href="https://docs.astral.sh/ruff/"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <img src="https://img.shields.io/badge/typing-strict-blue" alt="Typed">
</p>

A small, readable retrieval and RAG system in pure Python 3.14, built one subsystem at a time in the accompanying book,
[*Mini RAG*](docs/minirag-book/index.md). It sits on [minidb](https://github.com/stefano-bragaglia/mini-db-book) (the
`minidb-book` package, version 0.2.0 or later) and runs everything locally: embeddings and the language model run on
Apple Silicon through MLX, and nothing leaves your machine.

The running example is a **Character Bible**: the cast notebook of a novelist using the Snowflake method, kept as a
folder of Markdown files that the program indexes, searches, questions and checks for contradictions.

## What is in it

| Area | What | Where in the book |
|---|---|---|
| Vectors | a `VectorType` column, float32 and Base64 storage | [Ch. 3](docs/minirag-book/03-vectors-in-minidb.md) |
| Search | exact (`flat`) and approximate (`hnsw`) indexes registered in minidb | [Ch. 4](docs/minirag-book/04-similarity-search.md), [6](docs/minirag-book/06-fast-search-hnsw.md) |
| Measurement | recall, precision, MRR, MAP, nDCG; golden sets; building benchmarks | [Ch. 5](docs/minirag-book/05-measuring-retrieval.md) |
| Retrieval | chunking, BM25, reciprocal rank fusion, hybrid search | [Ch. 8](docs/minirag-book/08-chunking-and-hybrid-search.md) |
| RAG | a local-LLM client, a cited pipeline, faithfulness and citation metrics | [Ch. 9–11](docs/minirag-book/09-local-llms.md) |
| Tuning | parameter sweeps, train/test splits, fine-tuning with `mlx-embeddings-lora` | [Ch. 12](docs/minirag-book/12-tuning.md) |
| Application | a Markdown vault, `CharacterBible`, the `minirag` command line | [Ch. 13–14](docs/minirag-book/13-the-vault.md) |

## Install and try

```text
git clone https://github.com/stefano-bragaglia/mini-rag-book.git
cd mini-rag-book
uv python install 3.14
uv sync                       # no model needed
uv run python -m examples.run_tests
uv run minirag demo ./cast    # writes 8 demo characters and a golden set
uv run minirag search ./cast "who takes bribes?"
uv run minirag eval ./cast    # retrieval metrics on the demo golden set
```

On an Apple Silicon Mac, for real embeddings and a local model:

```text
uv sync --extra mlx
uv run mlx_lm.server --model mlx-community/Qwen3-4B-4bit      # in another terminal
uv run minirag ask ./cast "Who keeps the lighthouse?" --embedder mlx
```

Until `minidb-book` 0.2.0 is on PyPI, `pyproject.toml` points at a sibling checkout (`../mini-db-book`); delete the
`[tool.uv.sources]` table afterwards.

## Status: 0.1.0

| | |
|---|---|
| Core library, CLI, tests (coverage ≥ 90%, MLX shell excluded) | done |
| Book: 14 chapters, setup, complete code, answers, references | done |
| MLX paths (`MlxEmbedder`, `mlx_lm.server`, fine-tuning) | written to the packages' documentation, **not yet run**: check with [Appendix A](docs/minirag-book/appendix-a-setup.md) |
| macOS app (PyObjC) | planned for 0.2.0 ([roadmap](docs/minirag-book/14-the-character-bible.md#146-what-is-not-here-yet-the-macos-app)) |
| numpy backend | measured in the book (84x faster at 20,000 x 384), not in the core |

## Licenses

* **Code: GPL-3.0-or-later** (see [LICENSE](LICENSE)). The optional MLX extras include `mlx-embeddings`, which is
  GPL v3. The sibling `minidb-book` stays MIT.
* **Book text** (`docs/minirag-book/`): CC BY 4.0 ([license](docs/minirag-book/LICENSE)). The code listings in the book
  are covered by the GPL.

## Development

```text
uv run ruff format src tests examples tools
uv run ruff check src tests examples
uv run pyrefly check
uv run coverage run -m examples.run_tests && uv run coverage report
uv run python tools/build_book.py && uv run python tools/check_book.py   # rebuild and check the book
```

The Markdown in `docs/minirag-book/` is *generated* from `book-src/`: listings are included from the real code and
every session is run and recorded by `tools/build_book.py`. Edit `book-src/`, not the generated files.
