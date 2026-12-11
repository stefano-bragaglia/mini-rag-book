"""Check the built book: links and anchors resolve, sessions still produce their recorded output, diagrams look valid."""

import doctest
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "minirag-book"
MERMAID = ("flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram", "erDiagram", "gantt", "pie")


def slug(heading: str) -> str:
    """Return the GitHub anchor of a heading."""
    text = re.sub(r"[`*]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Return the anchors of every heading, outside code fences, plus explicit ``<a id>`` anchors."""
    plain = re.sub(r"```.*?```", "", text, flags=re.S)
    found = {slug(m.group(2)) for m in re.finditer(r"^(#{1,6})\s+(.*)$", plain, flags=re.M)}
    return found | set(re.findall(r'<a id="([^"]+)"', text))


def check_links(files: dict[str, str]) -> list[str]:
    """Check every relative link and anchor."""
    problems = []
    table = {name: anchors(text) for name, text in files.items()}
    for name, text in files.items():
        plain = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in re.findall(r"\]\(([^)\s]+)\)", plain):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            file, _, fragment = target.partition("#")
            file = file or name
            if file not in files and not (OUT / file).exists():
                problems.append(f"{name}: missing file {file}")
            elif fragment and file in table and fragment not in table[file]:
                problems.append(f"{name}: no anchor #{fragment} in {file}")
    return problems


def check_sessions(files: dict[str, str]) -> list[str]:
    """Re-run every session and compare with the recorded output."""
    problems = []
    for name, text in files.items():
        blocks = re.findall(r"```pycon\n(.*?)```", text, flags=re.S)
        if not blocks:
            continue
        namespace: dict[str, object] = {"__name__": "__book__"}
        runner = doctest.DocTestRunner(
            optionflags=doctest.ELLIPSIS | doctest.IGNORE_EXCEPTION_DETAIL | doctest.NORMALIZE_WHITESPACE
        )
        parser = doctest.DocTestParser()
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as scratch:
            os.chdir(scratch)
            try:
                for number, block in enumerate(blocks, start=1):
                    test = parser.get_doctest(block, namespace, f"{name}#{number}", name, 0)
                    failures = runner.run(
                        test, out=lambda s, n=name: problems.append(f"{n}: {s.strip()[:400]}"), clear_globs=False
                    )
                    namespace = test.globs
            finally:
                os.chdir(cwd)
    return problems


def check_diagrams(files: dict[str, str]) -> list[str]:
    """Check that every Mermaid block starts with a known diagram type and has balanced brackets."""
    problems = []
    for name, text in files.items():
        for block in re.findall(r"```mermaid\n(.*?)```", text, flags=re.S):
            first = block.strip().split()[0] if block.strip() else ""
            if (
                not first.startswith(MERMAID)
                or block.count("[") != block.count("]")
                or block.count("(") != block.count(")")
            ):
                problems.append(f"{name}: suspicious mermaid block starting {first!r}")
    return problems


def main() -> int:
    """Run all checks."""
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(OUT.glob("*.md"))}
    problems = check_links(files) + check_sessions(files) + check_diagrams(files)
    for problem in problems:
        print(problem)
    print(
        f"{len(files)} files, {sum(len(re.findall('```pycon', t)) for t in files.values())} sessions, {len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
