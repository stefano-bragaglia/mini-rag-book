"""Build the book: expand code directives, run and record sessions, add navigation, and write the Markdown files.

Run it with ``uv run python tools/build_book.py``. It reads ``book-src/*.md`` and writes ``docs/minirag-book/*.md``.

Directives in a source file:

* ``{{code:PATH}}`` or ``{{code:PATH::Name}}`` - a whole file, or one top-level class or function, from the real code.
* ``{{out:NAME}}`` - the saved output of an example script, from ``docs/minirag-book/outputs/NAME.txt``.
* ``{{allcode}}`` - every file of the project, for Appendix B.
* ``pycon`` blocks - sessions. Write only the ``>>>`` lines: the build runs them and records the real output.
"""

import ast
import contextlib
import io
import re
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "book-src"
OUT = ROOT / "docs" / "minirag-book"

CHAPTERS = [
    ("index", "Contents"),
    ("01-what-is-an-embedding", "Chapter 1 — What an Embedding Is"),
    ("02-making-embeddings", "Chapter 2 — Making Embeddings"),
    ("03-vectors-in-minidb", "Chapter 3 — Vectors in minidb"),
    ("04-similarity-search", "Chapter 4 — Similarity Search"),
    ("05-measuring-retrieval", "Chapter 5 — Measuring Retrieval"),
    ("06-fast-search-hnsw", "Chapter 6 — Fast Search: HNSW"),
    ("07-using-embeddings", "Chapter 7 — What Embeddings Are For"),
    ("08-chunking-and-hybrid-search", "Chapter 8 — Chunking and Hybrid Search"),
    ("09-local-llms", "Chapter 9 — Local Language Models"),
    ("10-rag-pipeline", "Chapter 10 — The RAG Pipeline"),
    ("11-measuring-rag", "Chapter 11 — Measuring RAG"),
    ("12-tuning", "Chapter 12 — Tuning and Fine-Tuning"),
    ("13-the-vault", "Chapter 13 — The Vault"),
    ("14-the-character-bible", "Chapter 14 — The Character Bible"),
    ("15-the-desktop-app", "Chapter 15 — The Desktop App"),
    ("appendix-a-setup", "Appendix A — Setup"),
    ("appendix-b-complete-code", "Appendix B — The Complete Code"),
    ("appendix-c-answers", "Appendix C — Answers"),
    ("references", "References"),
]


def symbol(path: Path, name: str) -> str:
    """Return the source of one top-level class or function, with its decorators."""
    text = path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef) and node.name == name:
            first = min([node.lineno, *[d.lineno for d in node.decorator_list]])
            return "\n".join(text.splitlines()[first - 1 : node.end_lineno])
    raise KeyError(f"{name} not found in {path}")


def listing(spec: str) -> str:
    """Expand a ``code`` directive into a fenced block headed by the file's path."""
    path_text, _, name = spec.partition("::")
    path = ROOT / path_text
    body = symbol(path, name) if name else path.read_text(encoding="utf-8").rstrip("\n")
    suffix = f" ({name})" if name else ""
    lang = {"toml": "toml", "yml": "yaml"}.get(path.suffix.lstrip("."), "python")
    return f"```{lang}\n# {path_text}{suffix}\n{body}\n```"


def all_code() -> str:
    """Return every project file as a section, in reading order."""
    files = ["pyproject.toml", ".github/workflows/ci.yml"]
    order = "vectors vector_type text embedders nearest hnsw store bm25 fusion metrics llm rag ragmetrics vault demo bible appmodel"
    order += " castmap consistency tuning finetune mlx_backend factory cli __main__ __init__"
    files += [f"src/minirag/{m}.py" for m in order.split()]
    files += [f"src/minirag/ui/{m}.py" for m in "__init__ app dialogs mapview theme window worker".split()]
    files += [f"examples/{n}.py" for n in ("hnsw_benchmark", "numpy_vs_python", "compare_retrieval", "run_tests")]
    files += [f"tests/{n}.py" for n in ("test_vectors", "test_search", "test_rag", "test_app", "test_ui")]
    parts = []
    for f in files:
        lang = "toml" if f.endswith(".toml") else "yaml" if f.endswith(".yml") else "python"
        text = (ROOT / f).read_text(encoding="utf-8").rstrip("\n")
        parts.append(f"## `{f}`\n\n```{lang}\n{text}\n```")
    return "\n\n".join(parts)


def run_session(source: str, namespace: dict[str, object]) -> str:
    """Run ``>>>`` lines one statement at a time and return the block with the recorded output."""
    lines = source.splitlines()
    examples: list[list[str]] = []
    for line in lines:
        if line.startswith(">>> "):
            examples.append([line[4:]])
        elif line.startswith("... ") or line == "...":
            examples[-1].append(line[4:])
    result: list[str] = []
    for example in examples:
        code = "\n".join(example)
        result.append(">>> " + example[0])
        result += [("... " + extra) for extra in example[1:]]
        buffer = io.StringIO()
        try:
            compiled = compile(code + "\n", "<book>", "single")
            with contextlib.redirect_stdout(buffer):
                exec(compiled, namespace)  # noqa: S102
        except Exception as error:  # noqa: BLE001
            buffer = io.StringIO()
            buffer.write("Traceback (most recent call last):\n  ...\n")
            buffer.write("".join(traceback.format_exception_only(type(error), error)))
        output = buffer.getvalue().rstrip("\n")
        output = "\n".join(line if line.strip() else "<BLANKLINE>" for line in output.split("\n")) if output else output
        if output:
            result.append(output)
    return "\n".join(result)


def expand(text: str) -> str:
    """Expand every directive and run every session in one source file."""
    text = re.sub(r"\{\{code:([^}]+)\}\}", lambda m: listing(m.group(1).strip()), text)
    text = re.sub(
        r"\{\{out:([^}]+)\}\}",
        lambda m: "```text\n" + (OUT / "outputs" / f"{m.group(1).strip()}.txt").read_text().rstrip("\n") + "\n```",
        text,
    )
    text = text.replace("{{allcode}}", all_code())
    text = re.sub(r"\{\{cited:([^}]+)\}\}", lambda m: cited_in(m.group(1).strip()), text)
    namespace: dict[str, object] = {"__name__": "__book__"}
    return re.sub(
        r"```pycon\n(.*?)```", lambda m: "```pycon\n" + run_session(m.group(1), namespace) + "\n```", text, flags=re.S
    )


def cited_in(anchor: str) -> str:
    """Return the "Cited in" line of one reference: links to every chapter that links to it."""
    titles = dict(CHAPTERS)
    found = [
        f"[{titles[name].split(' — ')[0]}]({name}.md)"
        for name, _ in CHAPTERS
        if (SRC / f"{name}.md").exists()
        and f"references.md#{anchor})" in (SRC / f"{name}.md").read_text(encoding="utf-8")
    ]
    return "Cited in: " + (", ".join(found) if found else "—")


def navigation(index: int) -> tuple[str, str]:
    """Return the header and footer navigation lines of chapter ``index``."""
    previous = f" · [← Previous: {CHAPTERS[index - 1][1]}]({CHAPTERS[index - 1][0]}.md)" if index > 1 else ""
    following = (
        f" · [Next: {CHAPTERS[index + 1][1]} →]({CHAPTERS[index + 1][0]}.md)" if index + 1 < len(CHAPTERS) else ""
    )
    line = "[🏠 Contents](index.md)"
    return line + previous, line + following


def main() -> None:
    """Build every file."""
    OUT.mkdir(parents=True, exist_ok=True)
    for index, (name, _) in enumerate(CHAPTERS):
        source = SRC / f"{name}.md"
        if not source.exists():
            print(f"missing {source.name}", file=sys.stderr)
            continue
        with tempfile.TemporaryDirectory() as scratch:
            import os  # noqa: PLC0415

            cwd = Path.cwd()
            os.chdir(scratch)
            try:
                body = expand(source.read_text(encoding="utf-8"))
            finally:
                os.chdir(cwd)
        if name == "index":
            (OUT / "index.md").write_text(body, encoding="utf-8")
            continue
        head, foot = navigation(index)
        (OUT / f"{name}.md").write_text(f"{head}\n\n{body.strip()}\n\n---\n\n{foot}\n", encoding="utf-8")
    print("built", len(CHAPTERS), "files")


if __name__ == "__main__":
    main()
