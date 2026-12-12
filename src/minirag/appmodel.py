"""Hold the application's state and actions, with no GUI toolkit in it: the window only shows what this module returns."""

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from minirag import consistency
from minirag.metrics import Benchmark
from minirag.metrics import Report
from minirag.metrics import evaluate
from minirag.vault import content_hash
from minirag.vault import new_character
from minirag.vault import render

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from minirag.bible import CharacterBible
    from minirag.bible import MapPoint
    from minirag.bible import SearchHit
    from minirag.bible import Similar
    from minirag.bible import SyncReport
    from minirag.rag import Answer
    from minirag.rag import Passage

MODES = ("keyword", "semantic", "hybrid")
"""The retrieval modes the evaluation tab compares."""
NO_BENCHMARK = "There is no benchmark.jsonl in this vault. Run `minirag demo` for an example, or see Chapter 5."


class ConflictError(Exception):
    """Say that a file changed on disk after the app read it, so saving would overwrite someone's work."""


@dataclass(frozen=True)
class CharacterView:
    """Hold what the window shows for one character.

    :param path: the character's file, relative to the vault.
    :param name: the character's name.
    :param text: the file's text, which is what the user edits.
    :param highlights: ``(start, length)`` ranges of ``text``, in UTF-16 units, as Qt counts them, that matched a search.
    :param digest: the hash of the file when it was read; saving compares it with the file on disk.
    :param portrait: the character's image bytes, if the file has one.
    """

    path: str
    name: str
    text: str
    highlights: tuple[tuple[int, int], ...]
    digest: str
    portrait: bytes | None


@dataclass(frozen=True)
class SearchResult:
    """Hold the outcome of one search.

    :param query: what was asked.
    :param hits: the matching chunks, best first.
    :param paths: the matching characters, best first, each once.
    """

    query: str
    hits: tuple[SearchHit, ...]
    paths: tuple[str, ...]


def highlight_ranges(text: str, snippets: Iterable[str]) -> tuple[tuple[int, int], ...]:
    r"""Find where each snippet occurs in a text, ignoring differences in white space.

    Chunks are made of whole sentences joined by single spaces, while the file may break lines anywhere; the
    ranges are ``(start, length)`` in UTF-16 units, because that is how Qt counts characters.

    >>> highlight_ranges("Ada keeps\nthe light. She waits.", ["Ada keeps the light."])
    ((0, 20),)
    >>> highlight_ranges("😀 Ada", ["Ada"])
    ((3, 3),)

    :param text: the text to search.
    :param snippets: the texts to look for.
    :return: the ranges, in order, without duplicates.
    """
    found: set[tuple[int, int]] = set()
    for snippet in snippets:
        words = snippet.split()
        if words:
            pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
            found.update(_span(text, match) for match in pattern.finditer(text))
    return tuple(sorted(found))


def body_markdown(text: str) -> str:
    r"""Return a character file without its front matter, ready to be drawn as Markdown.

    >>> body_markdown("---\nname: Ada\n---\n\n## Goal\nKeep the light.\n")
    '## Goal\nKeep the light.\n'
    >>> body_markdown("## Goal\nNo front matter.")
    '## Goal\nNo front matter.'

    :param text: the file's text.
    :return: the text after the leading ``---`` block, if there is one, without the blank lines that follow it.
    """
    match = re.match(r"---\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", text, re.DOTALL)
    return text[match.end() :].lstrip("\r\n") if match else text


def highlighted_lines(text: str, ranges: Iterable[tuple[int, int]]) -> list[str]:
    r"""Return the text of highlight ranges, line by line, to look for in a rendered view.

    >>> highlighted_lines("Ada keeps\nthe light. 😀 She waits.", [(0, 20), (21, 6)])
    ['Ada keeps', 'the light.', '😀 She']
    >>> highlighted_lines("abc", [])
    []

    :param text: the file's text.
    :param ranges: ``(start, length)`` in UTF-16 units, as :func:`highlight_ranges` gives them.
    :return: the non-empty lines of every range, white space trimmed.
    """
    units = text.encode("utf-16-le")
    lines: list[str] = []
    for start, length in ranges:
        piece = units[2 * start : 2 * (start + length)].decode("utf-16-le", errors="ignore")
        lines += [line.strip() for line in piece.splitlines() if line.strip()]
    return lines


def _span(text: str, match: re.Match[str]) -> tuple[int, int]:
    return _units(text[: match.start()]), _units(match.group())


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def scale_points(
    points: Sequence[tuple[float, float]], width: float, height: float, margin: float = 48.0
) -> list[tuple[float, float]]:
    """Fit map points into a drawing area, keeping the margin free and the proportions of the two axes independent.

    >>> scale_points([(0.0, 0.0), (1.0, 2.0)], 100, 100, margin=10)
    [(10.0, 10.0), (90.0, 90.0)]
    >>> scale_points([(5.0, 5.0)], 100, 50, margin=10)
    [(50.0, 25.0)]

    :param points: the map points; any scale.
    :param width: the drawing area's width.
    :param height: the drawing area's height.
    :param margin: the space to leave free on every side.
    :return: one ``(x, y)`` per point, inside the area; a lone coordinate, or points that agree on one axis, sit at the middle.
    """
    return [
        (_fit(x, [p[0] for p in points], width, margin), _fit(y, [p[1] for p in points], height, margin))
        for x, y in points
    ]


def _fit(value: float, values: Sequence[float], size: float, margin: float) -> float:
    low, high = min(values), max(values)
    if high == low:
        return size / 2
    return margin + (value - low) / (high - low) * (size - 2 * margin)


def describe_issues(issues: Sequence[consistency.Issue], names: dict[str, str]) -> str:
    """Write the consistency check's findings as plain text for a window.

    :param issues: the issues found.
    :param names: the character names by file path.
    :return: the text; a sentence saying so if there are none.
    """
    if not issues:
        return "No contradictions found."
    blocks = []
    for number, issue in enumerate(issues, start=1):
        who = " and ".join(names.get(path, path) for path in issue.characters)
        quotes = "".join(f'\n   "{quote}"' for quote in issue.quotes)
        blocks.append(f"{number}. {who}: {issue.description}{quotes}")
    return "\n\n".join(blocks)


def _label(passage: Passage) -> str:
    return passage.title if passage.score is None else f"{passage.title} ({passage.score:.3f})"


def _listing(answer: Answer, heading: str, numbers: Iterable[int], *, markdown: bool) -> list[str]:
    items = [f"[{n}] {_label(answer.passages[n - 1])}" for n in numbers]
    if markdown:
        return ["", f"**{heading}**", "", *(f"- {item}" for item in items)]
    return ["", f"{heading}:", *items]


def describe_answer(answer: Answer, *, markdown: bool = False) -> str:
    """Write an answer with the sources it cites.

    :param answer: the answer.
    :param markdown: whether to write Markdown (bold headings and bullet lists) for a view that draws it, instead
        of plain lines for a terminal.
    :return: the text: the answer, then the cited sources, then the retrieved passages it did not cite (so a
        missing fact can be traced to the search or to the model), then a warning about invented citations if any.
    """
    lines = [answer.text]
    if answer.cited:
        lines += _listing(answer, "Sources", answer.cited, markdown=markdown)
    unused = [n for n in range(1, len(answer.passages) + 1) if n not in answer.cited]
    if unused:
        lines += _listing(answer, "Retrieved, not cited", unused, markdown=markdown)
    if answer.invalid:
        lines += ["", f"Warning: the answer cites sources that do not exist: {list(answer.invalid)}."]
    return "\n".join(lines)


def describe_evaluation(reports: dict[str, Report]) -> str:
    """Write the retrieval comparison as a Markdown table: one row per metric, one column per retrieval mode.

    The best score of each row is in bold, and all of them are when they tie.

    >>> from minirag.metrics import Report
    >>> print(describe_evaluation({"a": Report({"mrr": 0.5}), "b": Report({"mrr": 0.75})}).splitlines()[2])
    | mrr | 0.500 | **0.750** |

    :param reports: the report of each retrieval mode.
    :return: the table, then a line saying what the cut-offs are.
    """
    modes = list(reports)
    lines = [f"| Metric | {' | '.join(modes)} |", f"|---|{'---:|' * len(modes)}"]
    for metric in next(iter(reports.values())).scores if reports else ():
        scores = [reports[mode].scores[metric] for mode in modes]
        best = max(scores)
        cells = [f"**{s:.3f}**" if s == best else f"{s:.3f}" for s in scores]
        lines.append(f"| {metric} | {' | '.join(cells)} |")
    return "\n".join(
        [*lines, "", "Higher is better. recall, precision and nDCG at 1, 5 and 10; MRR and MAP over the top 10."]
    )


class AppModel:
    """Everything the window can do, as plain methods.

    :param bible: the indexed cast. It is synchronized with its folder on creation.
    """

    def __init__(self, bible: CharacterBible) -> None:
        self.bible = bible
        self._digests: dict[str, str] = {}
        bible.sync()

    @property
    def has_llm(self) -> bool:
        """Tell whether questions and consistency checks can be answered.

        :return: ``True`` if the bible has a language model.
        """
        return self.bible.llm is not None

    def ask(self, question: str, k: int = 5) -> Answer:
        """Answer a question from the cast, citing it.

        :param question: the question.
        :param k: how many chunks to show the model.
        :return: the answer.
        :raises RuntimeError: if there is no language model.
        :raises LlmError: if the model fails.
        """
        return self.bible.ask(question, k)

    def benchmark(self) -> Benchmark | None:
        """Load the vault's golden set.

        :return: the benchmark, or ``None`` if the vault has no ``benchmark.jsonl``.
        """
        file = self.bible.folder / "benchmark.jsonl"
        return Benchmark.load(file) if file.exists() else None

    def cast_map(self) -> list[MapPoint]:
        """Place the characters on a map, in at most three groups.

        :return: one point per character.
        """
        return self.bible.cast_map(min(3, max(1, len(self.bible.names))))

    def check(self) -> list[consistency.Issue]:
        """Look for contradictions within and between characters.

        :return: the issues found.
        :raises RuntimeError: if there is no language model.
        :raises LlmError: if the model fails.
        """
        if self.bible.llm is None:
            raise RuntimeError("no language model: start `mlx_lm.server` and pass --llm-url")
        return consistency.check_all(self.bible.llm, self.bible)

    def create(self, name: str, role: str = "") -> str:
        """Start a new character file with the Snowflake sections.

        :param name: the character's name.
        :param role: the character's role; empty by default.
        :return: the new file's path.
        """
        path = self._free_path(re.sub(r"\W+", "-", name.strip().lower()).strip("-") or "character")
        _write(self.bible.folder / path, render(new_character(path, name.strip(), role)))
        self.bible.sync()
        return path

    def evaluate(self) -> dict[str, Report]:
        """Measure each retrieval mode on the vault's golden set.

        :return: the report of each mode.
        :raises FileNotFoundError: if the vault has no golden set.
        """
        golden = self.benchmark()
        if golden is None:
            raise FileNotFoundError(NO_BENCHMARK)
        return {
            mode: evaluate(lambda q, k, m=mode: self.bible.paths(q, k, m), golden)  # type: ignore[misc]
            for mode in MODES
        }

    def listing(self) -> list[tuple[str, str]]:
        """List the characters for the sidebar.

        :return: ``(path, name)`` pairs, sorted by name.
        """
        rows = self.bible.db.select("characters")
        return sorted(((str(r["path"]), str(r["name"])) for r in rows), key=lambda pair: pair[1].lower())

    def open(self, path: str, hits: Iterable[SearchHit] = ()) -> CharacterView:
        """Read a character's file, with the parts that matched a search marked.

        :param path: the character's file.
        :param hits: the chunks a search found; those of this character are highlighted.
        :return: what to show.
        :raises FileNotFoundError: if the file is gone.
        """
        data = (self.bible.folder / path).read_bytes()
        text = data.decode("utf-8", errors="replace")
        self._digests[path] = content_hash(data)
        ranges = highlight_ranges(text, (h.text for h in hits if h.path == path))
        return CharacterView(
            path, self.bible.names.get(path, path), text, ranges, self._digests[path], self._portrait(path)
        )

    def save(self, path: str, text: str, *, overwrite: bool = False) -> tuple[str, ...]:
        """Write a character's file and bring the index up to date.

        The file is written to a temporary name and then renamed, so a crash never leaves half a file.

        :param path: the character's file.
        :param text: the new content.
        :param overwrite: write even if the file changed on disk since it was read; ``False`` by default.
        :return: the problems the reader found in the saved text, for the user to look at.
        :raises ConflictError: if the file changed on disk after it was read, and ``overwrite`` is ``False``.
        """
        target = self.bible.folder / path
        if not overwrite and self._changed_on_disk(path, target):
            raise ConflictError(path)
        _write(target, text)
        report = self.bible.sync()
        self._digests[path] = content_hash(target.read_bytes())
        return report.problems.get(path, ())

    def search(self, query: str, k: int = 8, mode: str = "auto") -> SearchResult:
        """Find the chunks that match a query.

        :param query: what the user typed.
        :param k: how many chunks to return.
        :param mode: ``"semantic"``, ``"keyword"``, ``"hybrid"`` or ``"auto"`` (meaning alone for a small cast).
        :return: the hits, and the characters they belong to.
        """
        hits = tuple(self.bible.search(query, k, mode))  # type: ignore[arg-type]
        return SearchResult(query, hits, tuple(dict.fromkeys(h.path for h in hits)))

    def similar(self, path: str, k: int = 5) -> list[Similar]:
        """Find the characters most like one character.

        :param path: the character's file.
        :param k: how many to return.
        :return: the similar characters, most alike first.
        """
        return self.bible.similar(path, k)

    def sync(self) -> SyncReport:
        """Re-read the folder, for edits made outside the app.

        :return: what changed, and what could not be read cleanly.
        """
        return self.bible.sync()

    def _changed_on_disk(self, path: str, target: Path) -> bool:
        known = self._digests.get(path)
        return known is not None and target.exists() and content_hash(target.read_bytes()) != known

    def _free_path(self, stem: str) -> str:
        path, number = f"{stem}.md", 2
        while (self.bible.folder / path).exists():
            path, number = f"{stem}-{number}.md", number + 1
        return path

    def _portrait(self, path: str) -> bytes | None:
        rows = self.bible.db.select("characters", {"path": path})
        data = rows[0]["portrait"] if rows else None
        return data if isinstance(data, bytes) else None


def _write(target: Path, text: str) -> None:
    """Write a file without ever leaving it half-written."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp") as handle:
        handle.write(text)
    Path(handle.name).replace(target)
