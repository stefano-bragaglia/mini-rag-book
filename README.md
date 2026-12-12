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

With a language model and real embeddings (Apple Silicon or Linux; see below):

```text
uv run mlx_lm.server --model mlx-community/gemma-4-26b-a4b-it-4bit   # in another terminal
uv run minirag ask ./cast "Who keeps the lighthouse?" --embedder mlx
uv run minirag app ./cast                                             # the desktop window
```

## The desktop app

A PySide6 (Qt) window: search field in the toolbar (it searches, or asks while the Answer tab is showing), character list with matches highlighted,
similar characters, cast map, consistency check, evaluation tab, saving with a disk-conflict check, portraits. It runs
wherever Qt does. Its logic is in `minirag.appmodel` (no Qt), and the window is tested for real with Qt's offscreen
platform; what is not tested is how it looks on each operating system (it was run on Linux only). Chapter 15 explains it:
[§15.7](docs/minirag-book/15-the-desktop-app.md#157-what-was-verified).

## Platforms

One package. `pyproject.toml` picks the MLX variant for the machine with platform markers:

| Machine | MLX |
|---|---|
| Apple Silicon | `mlx` with its Metal backend (installed automatically) |
| Linux | the CPU build (`mlx-lm[cpu]`); for an NVIDIA GPU install `mlx[cuda12]` or `mlx[cuda13]` yourself (not tried here alongside the CPU build) |
| Intel Mac, Windows | skipped: `--embedder auto` (the default) falls back to `hashing`, which only matches shared words; or use or any OpenAI-compatible server (`--llm-url`) |

## Status: 0.5.8

| | |
|---|---|
| Core library, CLI, desktop app, tests (coverage ≥ 90%) | done |
| Book: 15 chapters, setup, complete code, answers, references | done |
| Desktop app on macOS and Windows | not run by the author (Linux, offscreen, only) |
| MLX paths (`MlxEmbedder`, `mlx_lm.server`, fine-tuning) | written to the packages' documentation, **not yet run**: check with [Appendix A](docs/minirag-book/appendix-a-setup.md) |
| numpy backend | measured in the book (84x faster at 20,000 x 384), not in the core |

Changes: 0.1.0 core and CLI; 0.2.0 a macOS app (PyObjC); 0.3.0 a split into two packages; 0.4.0 one package, with the
app rewritten in PySide6; 0.4.1 reasoning models no longer answer "None"; 0.4.2 `--embedder auto` by default; 0.4.3 answers list every retrieved passage; 0.4.4 keyword search ignores stop words ("who", "has"), which had pushed the right answer down in hybrid search; 0.4.5 `--mode auto` (the default): meaning-only search for a small cast with a real embedder; 0.4.6 answers show each passage's match score; 0.4.7 thinking models are told not to think (`--llm-think` turns it back on); 0.4.8 the default embedder is Qwen3-Embedding-0.6B (a 650 MB download on first use), after MiniLM scored relevant and unrelated chunks too close together; 0.4.9 Check reports each contradiction once and no longer calls a character arc a contradiction; 0.5.0 a new look for the window (Fusion style, one style sheet); 0.5.1 no Search/Ask switch: the search field asks while the Answer tab is showing; 0.5.2 the character is drawn as Markdown, with an Edit button for the source; 0.5.3 the Evaluation tab is a table, best score of each row in bold; 0.5.4 the Similar characters menu aligns the scores; 0.5.5 the Answer tab is drawn as Markdown; 0.5.6 a model reply with text or more braces after the JSON no longer makes Check fail; 0.5.7 embeddings and index are kept in `.minirag` inside the cast (`--state` to move it, `--no-state` for memory only), so only changed files are re-embedded; 0.5.8 closing the window while the model is working no longer prints a traceback.

## Licenses

* **Code: GPL-3.0-or-later** (see [LICENSE](LICENSE)). The MLX dependencies include `mlx-embeddings`, which is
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
