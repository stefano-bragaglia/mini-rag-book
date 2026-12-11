"""Split text into words, sentences and chunks: the raw material of retrieval."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

_WORD = re.compile(r"\w+", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    """Hold a piece of a document and where it came from.

    :param text: the chunk's text.
    :param section: the heading it sits under; empty if none.
    :param position: its order within the document, starting at 0.
    """

    text: str
    section: str = ""
    position: int = 0


def chunk_sections(markdown: str, *, max_words: int = 120) -> list[Chunk]:
    r"""Split Markdown by its headings, and long sections further by sentences.

    Structure-aware chunking: a character's "Motivation" stays together,
    and every chunk knows its heading.

    >>> [(c.section, c.text) for c in chunk_sections("## Goal\\nWin.\\n## Fear\\nLosing.")]
    [('Goal', 'Win.'), ('Fear', 'Losing.')]

    :param markdown: the document.
    :param max_words: the most words per chunk; longer sections are split on sentence boundaries.
    :return: the chunks in document order, without empty ones.
    """
    chunks: list[Chunk] = []
    for heading, body in _sections(markdown):
        for piece in chunk_sentences(body, max_words=max_words):
            chunks.append(Chunk(piece, heading, len(chunks)))
    return chunks


def chunk_sentences(text: str, *, max_words: int = 120) -> list[str]:
    """Pack whole sentences into chunks of at most ``max_words`` words.

    A single sentence longer than the limit becomes a chunk of its own.

    >>> chunk_sentences("One two. Three four. Five.", max_words=4)
    ['One two. Three four.', 'Five.']

    :param text: the text.
    :param max_words: the word limit per chunk.
    :return: the chunks, without empty ones.
    :raises ValueError: if ``max_words`` is less than 1.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(text):
        size = len(tokenize(sentence))
        if current and count + size > max_words:
            chunks.append(" ".join(current))
            current = []
            count = 0
        current.append(sentence)
        count += size
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_words(text: str, *, size: int = 100, overlap: int = 20) -> list[str]:
    """Cut text into windows of ``size`` words, each sharing ``overlap`` words with the previous one.

    Fixed-size chunking: simple and predictable, but blind to meaning.

    >>> chunk_words("a b c d e f", size=4, overlap=2)
    ['a b c d', 'c d e f']

    :param text: the text.
    :param size: the words per window.
    :param overlap: the words shared by neighbouring windows; less than ``size``.
    :return: the windows, in order.
    :raises ValueError: if ``size`` is less than 1 or ``overlap`` is not in ``[0, size)``.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    step = size - overlap
    windows = [" ".join(words[i : i + size]) for i in range(0, max(len(words) - overlap, 1), step)]
    return [w for w in windows if w]


def split_sentences(text: str) -> list[str]:
    """Split text after ``.``, ``!`` and ``?`` followed by whitespace.

    >>> split_sentences("Hi there. How are you? Fine!")
    ['Hi there.', 'How are you?', 'Fine!']

    :param text: the text.
    :return: the non-empty sentences.
    """
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def tokenize(text: str) -> list[str]:
    """Lower-case a text and return its words.

    >>> tokenize("Ada's 2nd act!")
    ['ada', 's', '2nd', 'act']

    :param text: the text.
    :return: the words, in order.
    """
    return _WORD.findall(text.lower())


def _sections(markdown: str) -> Iterator[tuple[str, str]]:
    """Yield ``(heading, body)`` for every section, plus any text before the first heading."""
    matches = list(_HEADING.finditer(markdown))
    if not matches or matches[0].start() > 0:
        yield "", markdown[: matches[0].start() if matches else len(markdown)].strip()
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        yield match.group(2), markdown[match.end() : end].strip()
