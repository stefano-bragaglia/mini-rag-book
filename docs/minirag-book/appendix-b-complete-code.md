[🏠 Contents](index.md) · [← Previous: Appendix A — Setup](appendix-a-setup.md)

# Appendix B — The Complete Code

Every file of the project at version 0.1.0, as it is in the repository, in reading order. Unlike the earlier chapters, which show only the code each chapter discusses, this appendix is the *whole* of it. The listings are assembled by the build script from the real files, so they cannot drift from what runs.

## `pyproject.toml`

```toml
[project]
name = "minirag-book"
version = "0.1.0"
description = "Embeddings, vector search and RAG on top of a small relational database, built one chapter at a time in an accompanying book"
readme = "README.md"
authors = [
    { name = "Stefano Bragaglia", email = "stefano-bragaglia@users.noreply.github.com" }
]
license = "GPL-3.0-or-later"
license-files = ["LICENSE"]
requires-python = ">=3.14"
dependencies = ["minidb-book>=0.2.0"]
keywords = ["embeddings", "rag", "vector-search", "hnsw", "mlx", "database", "education", "learning"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "Intended Audience :: Education",
    "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.14",
    "Topic :: Education",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Typing :: Typed",
]

[project.optional-dependencies]
# Apple Silicon only: real embedding models, a local LLM, and embedding fine-tuning.
mlx = [
    "mlx-embeddings; sys_platform == 'darwin' and platform_machine == 'arm64'",
    "mlx-embeddings-lora; sys_platform == 'darwin' and platform_machine == 'arm64'",
    "mlx-lm; sys_platform == 'darwin' and platform_machine == 'arm64'",
]

[project.scripts]
minirag = "minirag.cli:main"

[project.urls]
Homepage = "https://github.com/stefano-bragaglia/mini-rag-book"
Documentation = "https://github.com/stefano-bragaglia/mini-rag-book/blob/main/docs/minirag-book/index.md"
Source = "https://github.com/stefano-bragaglia/mini-rag-book"
Issues = "https://github.com/stefano-bragaglia/mini-rag-book/issues"

[dependency-groups]
dev = ["ruff>=0.15", "pyrefly", "xenon", "coverage"]

[build-system]
requires = ["uv_build>=0.13.7,<0.14.0"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "minirag"  # the distribution is "minirag-book"; the import name stays "minirag"

# Until minidb-book 0.2.0 is on PyPI, use the sibling checkout (../mini-db-book).
# Delete this table once it is published.
[tool.uv.sources]
minidb-book = { path = "../mini-db-book", editable = true }

# ---------------------------------------------------------------------------
# Ruff — linter + formatter
# ---------------------------------------------------------------------------
[tool.ruff]
line-length = 120
target-version = "py314"
src = ["src"]
extend-exclude = [".idea"]

[tool.ruff.lint]
select = ["ALL"]
ignore = [
    "D105", # docstring in magic methods (dunders are not documented)
    "D107", # docstring in __init__ (the class docstring covers it)
    "EM", # exception message must not be a string literal
    "TRY003", # long messages outside the exception class
    "CPY", # copyright header
    "COM812", # trailing comma (conflicts with the formatter)
    "T201", # print
    "S101", # assert
    "PLR2004", # magic values in comparisons
    "PLR0913", # too many arguments
    "E501", # line too long (the formatter handles it)
]

[tool.ruff.lint.isort]
force-single-line = true

[tool.ruff.lint.pydocstyle]
convention = "pep257"

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["D", "PT", "SLF001", "PLC0415"]
"examples/**" = ["INP001"]

[tool.ruff.lint.mccabe]
max-complexity = 5

[tool.ruff.format]
docstring-code-format = true

# ---------------------------------------------------------------------------
# Pyrefly — type checker
# ---------------------------------------------------------------------------
[tool.pyrefly]
preset = "strict"
project-includes = ["src"]
python-version = "3.14"
search-path = ["src"]

[tool.pyrefly.errors]
unused-call-result = false

[tool.coverage.run]
source = ["minirag"]
omit = ["*/mlx_backend.py"]  # needs Apple Silicon; see Chapter 2

[tool.coverage.report]
fail_under = 90
show_missing = true
```

## `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5

      - uses: astral-sh/setup-uv@v6

      - run: uv python install 3.14

      # Remove this step, and [tool.uv.sources] in pyproject.toml, once minidb-book 0.2.0 is on PyPI.
      - name: Fetch the sibling minidb project
        run: git clone --depth 1 https://github.com/stefano-bragaglia/mini-db-book ../mini-db-book

      - run: uv sync

      - run: uv run ruff format --check src tests examples tools

      - run: uv run ruff check src tests examples

      - run: uv run pyrefly check

      - run: uv run coverage run -m examples.run_tests

      - run: uv run coverage report

      - run: uv build
```

## `src/minirag/vectors.py`

```python
"""Do the vector arithmetic of the book in pure Python: dot product, cosine, and a compact binary form."""

import array
import base64
import math
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

type Vector = tuple[float, ...]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine of the angle between two vectors: 1 for the same direction, 0 for unrelated.

    >>> round(cosine((1.0, 0.0), (1.0, 1.0)), 4)
    0.7071

    :param a: the first vector.
    :param b: the second vector, of the same length.
    :return: the cosine similarity; 0.0 if either vector is all zeros.
    :raises ValueError: if the lengths differ.
    """
    denominator = norm(a) * norm(b)
    return dot(a, b) / denominator if denominator else 0.0


def decode(text: str) -> Vector:
    """Turn the Base64 text made by :func:`encode` back into a vector.

    >>> decode(encode((1.5, -2.0)))
    (1.5, -2.0)

    :param text: the Base64 text.
    :return: the vector, in float32 precision.
    :raises ValueError: if the text is not valid Base64 or not a whole number of float32 values.
    """
    return unpack(base64.b64decode(text, validate=True))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the dot product of two vectors.

    >>> dot((1.0, 2.0), (3.0, 4.0))
    11.0

    :param a: the first vector.
    :param b: the second vector, of the same length.
    :return: the sum of the products of matching entries.
    :raises ValueError: if the lengths differ.
    """
    return math.sumprod(a, b)


def encode(vector: Sequence[float]) -> str:
    """Pack a vector as float32 and return it as Base64 text, four bytes per number.

    :param vector: the vector.
    :return: ASCII text, a third larger than the raw bytes and much smaller than JSON numbers.
    """
    return base64.b64encode(pack(vector)).decode("ascii")


def mean(vectors: Sequence[Sequence[float]]) -> Vector:
    """Return the component-wise average of some vectors.

    >>> mean([(0.0, 2.0), (2.0, 4.0)])
    (1.0, 3.0)

    :param vectors: at least one vector, all of the same length.
    :return: the centroid.
    :raises ValueError: if there are no vectors or the lengths differ.
    """
    if not vectors:
        raise ValueError("mean of no vectors")
    return tuple(math.fsum(column) / len(vectors) for column in zip(*vectors, strict=True))


def norm(a: Iterable[float]) -> float:
    """Return the length of a vector.

    >>> norm((3.0, 4.0))
    5.0

    :param a: the vector.
    :return: its Euclidean norm.
    """
    return math.hypot(*a)


def normalize(a: Sequence[float]) -> Vector:
    """Scale a vector to length 1, so that the dot product of two such vectors is their cosine.

    >>> normalize((3.0, 4.0))
    (0.6, 0.8)

    :param a: a non-zero vector.
    :return: the unit vector in the same direction.
    :raises ValueError: if ``a`` is all zeros.
    """
    length = norm(a)
    if not length:
        raise ValueError("cannot normalize the zero vector")
    return tuple(x / length for x in a)


def pack(vector: Sequence[float]) -> bytes:
    """Pack a vector as little-endian float32 bytes.

    :param vector: the vector.
    :return: four bytes per entry.
    """
    values = array.array("f", vector)
    if sys.byteorder == "big":  # pragma: no cover - the machines we target are little-endian
        values.byteswap()
    return values.tobytes()


def round32(vector: Sequence[float]) -> Vector:
    """Round every entry to float32 precision, the precision at which vectors are stored.

    >>> round32((0.1,))
    (0.10000000149011612,)

    :param vector: the vector.
    :return: the same vector as it will come back from storage.
    """
    return unpack(pack(vector))


def unpack(data: bytes) -> Vector:
    """Turn the bytes made by :func:`pack` back into a vector.

    :param data: little-endian float32 bytes.
    :return: the vector.
    :raises ValueError: if the length is not a multiple of four.
    """
    values = array.array("f")
    values.frombytes(data)
    if sys.byteorder == "big":  # pragma: no cover
        values.byteswap()
    return tuple(values)
```

## `src/minirag/vector_type.py`

```python
"""Define the ``Vector`` column type that lets minidb store embeddings."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import override

from minidb.errors import DomainError
from minidb.types import Type

from minirag.vectors import decode
from minirag.vectors import encode
from minirag.vectors import round32

if TYPE_CHECKING:
    from minidb.values import Primitive
    from minidb.values import Value

    from minirag.vectors import Vector


@dataclass(frozen=True)
class VectorType(Type[tuple[float, ...]]):
    """Hold a fixed-size vector of finite floats, stored with float32 precision.

    Input may be any sequence of numbers; the canonical value is a tuple, which
    is immutable and hashable. In a snapshot or log the vector is Base64 text.

    >>> VectorType(2).normalize([1, 0.5])
    (1.0, 0.5)

    :param dim: the number of entries every value must have.
    """

    dim: int
    exact_types: ClassVar[tuple[type, ...]] = (tuple,)

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("dim must be at least 1")

    @override
    def coerce(self, value: object) -> Vector:
        if isinstance(value, str | bytes) or not isinstance(value, Iterable):
            raise self.error(value, "expected a sequence of numbers")
        try:
            return round32([float(x) for x in value])
        except TypeError, ValueError:
            raise self.error(value, "entries must be numbers") from None

    @override
    def from_primitive(self, value: Primitive) -> Vector | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise self.error(value, "expected Base64 text")
        try:
            result = decode(value)
        except ValueError:
            raise self.error(value, "not a valid encoded vector") from None
        self.validate(result)
        return result

    @override
    def to_primitive(self, value: Value | None) -> Primitive:
        return encode(value) if isinstance(value, tuple) else None

    @override
    def validate(self, value: object) -> None:
        super().validate(value)
        if not isinstance(value, tuple):
            return
        if len(value) != self.dim:
            raise DomainError(f"{value[:3]!r}... has {len(value)} entries, expected {self.dim}")
        if not all(math.isfinite(x) for x in value):
            raise self.error(value, "NaN and infinities are not allowed")
```

## `src/minirag/text.py`

```python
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
```

## `src/minirag/embedders.py`

```python
"""Define what an embedder is, and the dependency-free embedder used for tests and first steps."""

import hashlib
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.text import tokenize
from minirag.vectors import Vector
from minirag.vectors import normalize
from minirag.vectors import round32

if TYPE_CHECKING:
    from collections.abc import Sequence


class Embedder(Protocol):
    """Describe anything that turns text into vectors.

    Many retrieval models want queries and documents prepared differently
    (a query prefix, for example), so the two have separate methods.

    :ivar name: an identifier of the model, used to keep stored vectors apart.
    :ivar dim: the length of every vector.
    """

    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages that will be stored and searched.

        :param texts: the passages.
        :return: one unit-length vector per text, in order.
        """
        ...

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed questions that will be matched against stored passages.

        :param texts: the queries.
        :return: one unit-length vector per text, in order.
        """
        ...


class HashingEmbedder:
    """Embed text by feature hashing: every word and word pair adds to one of ``dim`` buckets.

    No model and no download: the vector is a bag of words squeezed into a fixed size, so
    texts that *share words* are close and texts that merely *mean* the same are not. That
    is exactly the limit that real embedding models remove; see Chapter 2.

    >>> e = HashingEmbedder(dim=64)
    >>> a, b = e.embed_documents(["the old sailor", "a young sailor"])
    >>> len(a), round(sum(x * x for x in a), 6)
    (64, 1.0)

    :param dim: the vector size; 256 by default.
    :param bigrams: whether pairs of neighbouring words count as features too; ``True`` by default.
    :raises ValueError: if ``dim`` is less than 8.
    """

    def __init__(self, dim: int = 256, *, bigrams: bool = True) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.bigrams = bigrams
        self.name = f"hashing-{dim}{'-bi' if bigrams else ''}"

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages; see :class:`Embedder`.

        :param texts: the passages.
        :return: one unit-length vector per text; a text without words gets a fixed unit vector.
        """
        return [self._embed(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed queries the same way as documents, since hashing needs no prefix.

        :param texts: the queries.
        :return: one unit-length vector per text.
        """
        return [self._embed(text) for text in texts]

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        return number % self.dim, 1.0 if (number >> 63) & 1 else -1.0  # the sign keeps collisions unbiased

    def _embed(self, text: str) -> Vector:
        words = tokenize(text)
        features = list(words)
        if self.bigrams:
            features += [f"{a} {b}" for a, b in pairwise(words)]
        values = [0.0] * self.dim
        for feature in features:
            bucket, sign = self._bucket(feature)
            values[bucket] += sign
        if not any(values):
            values[0] = 1.0
        return round32(normalize(values))
```

## `src/minirag/nearest.py`

```python
"""Define vector indexes for minidb: the exact flat index and the shared machinery."""

import heapq
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Protocol

from minidb.index import KeyedIndex

from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from minidb.index import Index
    from minidb.values import Value

    from minirag.vectors import Vector


class NearestIndex(Protocol):
    """Describe an index that can find the stored vectors most similar to a query."""

    def search(self, query: Vector, k: int) -> list[tuple[int, float]]:
        """Return the ``k`` most similar rows.

        :param query: the query vector.
        :param k: how many rows to return.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        ...


def is_nearest(index: Index) -> bool:
    """Tell whether ``index`` can answer nearest-neighbour searches.

    :param index: any minidb index.
    :return: ``True`` if it has a ``search`` method.
    """
    return callable(getattr(index, "search", None))


class VectorIndex(KeyedIndex):
    """Hold the unit vectors of one column, keyed by rowid; the base of both vector indexes.

    Vectors are normalized on the way in, so the dot product of two stored
    vectors is their cosine. A row whose vector is all zeros is not indexed.

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored: two rows may hold the same vector.
    :raises ValueError: if more than one column is given.
    """

    kind: ClassVar[str] = "vector"

    def __init__(self, name: str, columns: Iterable[str], *, unique: bool = False) -> None:
        super().__init__(name, columns, unique=unique)
        if len(self.columns) != 1:
            raise ValueError("a vector index covers exactly one column")
        self._vectors: dict[int, Vector] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def add(self, rowid: int, row: Mapping[str, Value | None]) -> None:
        """Record that ``rowid`` holds ``row``.

        :param rowid: the row's rowid.
        :param row: the row's values.
        """
        key = self.key_of(row)
        vector = key[0] if key else None
        if isinstance(vector, tuple) and any(vector):
            self._vectors[rowid] = normalize(vector)
            self._insert(rowid)

    def distinct_keys(self) -> int:
        """Return the number of different vectors in the index.

        :return: the count.
        """
        return len(set(self._vectors.values()))

    def lookup(self, key: tuple[Value | None, ...]) -> set[int]:
        """Return the rowids whose vector is exactly ``key``'s (up to scaling).

        :param key: a one-element key holding a vector.
        :return: a new set.
        """
        vector = key[0]
        if not isinstance(vector, tuple) or not any(vector):
            return set()
        unit = normalize(vector)
        return {rowid for rowid, v in self._vectors.items() if v == unit}

    def remove(self, rowid: int, row: Mapping[str, Value | None]) -> None:  # noqa: ARG002
        """Forget that ``rowid`` holds ``row``.

        :param rowid: the row's rowid.
        :param row: the values the row had; unused, since the index knows its own vectors.
        """
        if rowid in self._vectors:
            self._delete(rowid)
            del self._vectors[rowid]

    def _delete(self, rowid: int) -> None:
        """Do the structure-specific part of a removal; the base class has nothing to do."""

    def _insert(self, rowid: int) -> None:
        """Do the structure-specific part of an insertion; the base class has nothing to do."""


class FlatIndex(VectorIndex):
    """Search by comparing the query with every stored vector: exact, and fine for thousands of rows.

    >>> index = FlatIndex("by_vec", ["vec"])
    >>> index.add(1, {"vec": (1.0, 0.0)})
    >>> index.add(2, {"vec": (0.0, 1.0)})
    >>> index.search((0.9, 0.1), k=1)[0][0]
    1

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored.
    """

    kind: ClassVar[str] = "flat"

    def search(self, query: Vector, k: int) -> list[tuple[int, float]]:
        """Return the ``k`` stored vectors most similar to ``query``, by exact comparison.

        :param query: the query vector (any length-matching, non-zero vector).
        :param k: how many rows to return.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        if not any(query):
            return []
        unit = normalize(query)
        scored = ((dot(unit, vector), rowid) for rowid, vector in self._vectors.items())
        return [(rowid, score) for score, rowid in heapq.nlargest(k, scored)]
```

## `src/minirag/hnsw.py`

```python
"""Build a Hierarchical Navigable Small World graph: approximate nearest-neighbour search in a few hops."""

import heapq
import math
import random
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import override

from minirag.nearest import VectorIndex
from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Iterable

    from minirag.vectors import Vector

type Candidate = tuple[float, int]  # (distance, rowid)


class HnswIndex(VectorIndex):
    """Search a layered proximity graph, after Malkov and Yashunin's HNSW.

    Every vector is a node. Upper layers hold few nodes and long hops; layer 0 holds all of
    them. A search drops from the top layer, greedily walking towards the query, then
    explores a small neighbourhood on layer 0. It is *approximate*: it may miss a true neighbour.

    Distances are ``1 - cosine``. The random level of each node comes from a seeded generator,
    so the same insertions always build the same graph.

    :param name: the index's name.
    :param columns: the indexed column; exactly one.
    :param unique: ignored.
    :param m: how many neighbours a node keeps on upper layers (twice as many on layer 0).
    :param ef_construction: how wide the search is while inserting; larger builds a better graph, slower.
    :param ef_search: how wide the search is when querying; larger is more accurate, slower.
    :param seed: the seed of the level generator.
    """

    kind: ClassVar[str] = "hnsw"

    def __init__(
        self,
        name: str,
        columns: Iterable[str],
        *,
        unique: bool = False,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 0,
    ) -> None:
        super().__init__(name, columns, unique=unique)
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._rng = random.Random(seed)  # noqa: S311 - not for security
        self._level_scale = 1 / math.log(m)
        self._links: list[dict[int, list[int]]] = []
        self._levels: dict[int, int] = {}
        self._entry: int | None = None

    def search(self, query: Vector, k: int, ef: int | None = None) -> list[tuple[int, float]]:
        """Return approximately the ``k`` stored vectors most similar to ``query``.

        :param query: the query vector.
        :param k: how many rows to return.
        :param ef: the search width; ``None`` (the default) uses ``ef_search``. It is at least ``k``.
        :return: ``(rowid, cosine similarity)`` pairs, most similar first.
        """
        if self._entry is None or not any(query):
            return []
        unit = normalize(query)
        entry = self._descend(unit, self._entry, down_to=1)
        found = self._search_layer(unit, [entry], max(ef or self.ef_search, k), 0)
        return [(rowid, 1.0 - distance) for distance, rowid in found[:k]]

    def _cap(self, layer: int) -> int:
        return 2 * self.m if layer == 0 else self.m

    def _connect(self, node: int, new: int, layer: int) -> None:
        """Link ``node`` to ``new``, dropping its farthest link if it has too many."""
        neighbours = self._links[layer][node]
        neighbours.append(new)
        if len(neighbours) > self._cap(layer):
            neighbours.sort(key=lambda other: self._distance(self._vectors[node], other))
            del neighbours[self._cap(layer) :]

    def _consider(self, query: Vector, node: int, candidates: list[Candidate], best: list[Candidate], ef: int) -> None:
        distance = 1.0 - dot(query, self._vectors[node])
        if len(best) < ef or distance < -best[0][0]:
            heapq.heappush(candidates, (distance, node))
            heapq.heappush(best, (-distance, node))
            if len(best) > ef:
                heapq.heappop(best)

    @override
    def _delete(self, rowid: int) -> None:
        for layer in range(self._levels.pop(rowid) + 1):
            del self._links[layer][rowid]
            for neighbours in self._links[layer].values():  # links are one-way: scan for incoming ones
                if rowid in neighbours:
                    neighbours.remove(rowid)
        if self._entry == rowid:
            self._entry = max(self._levels, key=self._levels.__getitem__, default=None)

    def _descend(self, query: Vector, entry: int, *, down_to: int) -> int:
        """Walk greedily from the top layer to ``down_to``, returning the closest node found."""
        top = self._levels[entry]
        for layer in range(top, down_to - 1, -1):
            entry = self._search_layer(query, [entry], 1, layer)[0][1]
        return entry

    def _distance(self, query: Vector, node: int) -> float:
        return 1.0 - dot(query, self._vectors[node])

    @override
    def _insert(self, rowid: int) -> None:
        level = int(-math.log(1.0 - self._rng.random()) * self._level_scale)
        while len(self._links) <= level:
            self._links.append({})
        self._levels[rowid] = level
        for layer in range(level + 1):
            self._links[layer][rowid] = []
        if self._entry is None:
            self._entry = rowid
            return
        self._wire(rowid, level)
        if level > self._levels[self._entry]:
            self._entry = rowid

    def _search_layer(self, query: Vector, entries: list[int], ef: int, layer: int) -> list[Candidate]:
        """Explore one layer from ``entries``, returning up to ``ef`` closest ``(distance, rowid)``, nearest first."""
        visited = set(entries)
        candidates = [(self._distance(query, e), e) for e in entries]
        heapq.heapify(candidates)
        best = [(-d, e) for d, e in candidates]
        heapq.heapify(best)
        while candidates:
            distance, node = heapq.heappop(candidates)
            if len(best) >= ef and distance > -best[0][0]:
                break
            for neighbour in self._links[layer][node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    self._consider(query, neighbour, candidates, best, ef)
        return sorted((-negated, node) for negated, node in best)

    def _wire(self, rowid: int, level: int) -> None:
        """Connect a new node to its nearest neighbours on every layer it lives on."""
        vector = self._vectors[rowid]
        assert self._entry is not None
        top = self._levels[self._entry]
        entry = self._entry
        for layer in range(top, level, -1):
            entry = self._search_layer(vector, [entry], 1, layer)[0][1]
        entries = [entry]
        for layer in range(min(top, level), -1, -1):
            found = [(d, n) for d, n in self._search_layer(vector, entries, self.ef_construction, layer) if n != rowid]
            self._links[layer][rowid] = [n for _, n in found[: self._cap(layer)]]
            for _, neighbour in found[: self._cap(layer)]:
                self._connect(neighbour, rowid, layer)
            entries = [n for _, n in found] or entries
```

## `src/minirag/store.py`

```python
"""Extend minidb with nearest-neighbour search: register the vector indexes and add ``nearest()``."""

import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minidb.database import Database
from minidb.table import INDEX_KINDS

from minirag.hnsw import HnswIndex
from minirag.nearest import FlatIndex
from minirag.nearest import is_nearest
from minirag.vectors import dot
from minirag.vectors import normalize

if TYPE_CHECKING:
    from minidb.values import Row

    from minirag.vectors import Vector

INDEX_KINDS["flat"] = FlatIndex
INDEX_KINDS["hnsw"] = HnswIndex


@dataclass(frozen=True)
class Hit:
    """Hold one search result.

    :param rowid: the row's rowid.
    :param row: a copy of the row.
    :param score: the cosine similarity to the query, between -1 and 1.
    """

    rowid: int
    row: Row
    score: float


class VectorDatabase(Database):
    """Add similarity search to a minidb :class:`~minidb.database.Database`.

    Everything else (tables, constraints, transactions, persistence) is inherited unchanged.

    >>> from minidb.schema import Column
    >>> from minidb.types import Text
    >>> from minirag.vector_type import VectorType
    >>> db = VectorDatabase()
    >>> _ = db.create_table("docs", [Column("title", Text()), Column("vec", VectorType(2))])
    >>> _ = db.table("docs").create_index("docs_vec", ["vec"], kind="flat")
    >>> _ = db.insert("docs", {"title": "east", "vec": (1.0, 0.0)})
    >>> _ = db.insert("docs", {"title": "north", "vec": (0.0, 1.0)})
    >>> db.nearest("docs", "vec", (0.9, 0.2), k=1)[0].row["title"]
    'east'
    """

    def nearest(self, table: str, column: str, query: Vector, k: int = 5) -> list[Hit]:
        """Return the ``k`` rows whose ``column`` vector is most similar to ``query``.

        Uses a vector index on the column if there is one (``"flat"`` is exact, ``"hnsw"`` is
        approximate), and otherwise compares with every row.

        :param table: the table's name.
        :param column: the vector column.
        :param query: the query vector.
        :param k: how many rows to return; 5 by default.
        :return: the hits, most similar first.
        :raises SchemaError: if the table or column does not exist.
        """
        with self.reading():
            t = self.table(table)
            t.schema.column(column)
            index = next((i for i in t.indexes.values() if i.columns == (column,) and is_nearest(i)), None)
            ranked = index.search(query, k) if index else self._scan(table, column, query, k)  # type: ignore[attr-defined]
            return [Hit(rowid, dict(t.rows[rowid]), score) for rowid, score in ranked]

    def _scan(self, table: str, column: str, query: Vector, k: int) -> list[tuple[int, float]]:
        if not any(query):
            return []
        unit = normalize(query)
        rows = self.table(table).rows
        scored = (
            (dot(unit, normalize(v)), rowid)
            for rowid, row in rows.items()
            if isinstance(v := row[column], tuple) and any(v)
        )
        return [(rowid, score) for score, rowid in heapq.nlargest(k, scored)]
```

## `src/minirag/bm25.py`

```python
"""Rank documents by keyword matching with Okapi BM25, the classic lexical baseline."""

import heapq
import math
from collections import Counter
from typing import TYPE_CHECKING

from minirag.text import tokenize

if TYPE_CHECKING:
    from collections.abc import Hashable


class Bm25Index[K: Hashable]:
    """Index documents and rank them against a query with BM25.

    The score rewards query words that are *rare* in the collection (IDF) and that appear
    often in the document, with diminishing returns (``k1``) and a penalty for long
    documents (``b``).

    >>> index = Bm25Index[str]()
    >>> index.add("a", "the captain sails the ship")
    >>> index.add("b", "a baker bakes bread")
    >>> index.search("ship captain", k=1)[0][0]
    'a'

    :param k1: term-frequency saturation; 1.5 by default.
    :param b: length normalization from 0 (none) to 1 (full); 0.75 by default.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[K, Counter[str]] = {}
        self._postings: dict[str, set[K]] = {}
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, key: K, text: str) -> None:
        """Index a document, replacing any earlier one under the same key.

        :param key: the document's identifier.
        :param text: its text.
        """
        self.remove(key)
        counts = Counter(tokenize(text))
        self._docs[key] = counts
        self._total_length += counts.total()
        for word in counts:
            self._postings.setdefault(word, set()).add(key)

    def remove(self, key: K) -> None:
        """Forget a document; unknown keys are ignored.

        :param key: the document's identifier.
        """
        counts = self._docs.pop(key, None)
        if counts is None:
            return
        self._total_length -= counts.total()
        for word in counts:
            self._postings[word].discard(key)
            if not self._postings[word]:
                del self._postings[word]

    def search(self, query: str, k: int = 10) -> list[tuple[K, float]]:
        """Return the ``k`` best-matching documents.

        :param query: the query text.
        :param k: how many documents to return.
        :return: ``(key, score)`` pairs, best first; documents sharing no word with the query are left out.
        """
        scores: dict[K, float] = {}
        for word in set(tokenize(query)):
            for key in self._postings.get(word, ()):
                scores[key] = scores.get(key, 0.0) + self._score(word, key)
        return heapq.nlargest(k, scores.items(), key=lambda item: item[1])

    def _idf(self, word: str) -> float:
        n = len(self._docs)
        containing = len(self._postings[word])
        return math.log(1 + (n - containing + 0.5) / (containing + 0.5))

    def _score(self, word: str, key: K) -> float:
        counts = self._docs[key]
        frequency = counts[word]
        average = self._total_length / len(self._docs)
        length = 1 - self.b + self.b * counts.total() / average
        return self._idf(word) * frequency * (self.k1 + 1) / (frequency + self.k1 * length)
```

## `src/minirag/fusion.py`

```python
"""Combine several rankings into one: reciprocal rank fusion."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import Sequence


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]], *, k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[K, float]]:
    """Merge rankings by summing ``1 / (k + rank)`` for every list an item appears in.

    It uses only *positions*, so lists with incomparable scores (BM25 and cosine) can be combined.

    >>> reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=1)[0][0]
    'a'

    :param rankings: the ranked lists, best first.
    :param k: the damping constant; the original paper used 60.
    :param weights: one weight per list; ``None`` (the default) weighs all equally.
    :return: ``(item, fused score)`` pairs, best first; ties keep first-seen order.
    :raises ValueError: if the number of weights differs from the number of lists.
    """
    weights = weights if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[K, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + position)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
```

## `src/minirag/metrics.py`

```python
"""Measure retrieval quality: recall, precision, MRR, MAP and nDCG, and a benchmark runner."""

import json
import math
import random
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from pathlib import Path


def average_precision(ranked: Sequence[str], relevant: Mapping[str, int]) -> float:
    """Return the mean of the precision at each rank where a relevant item appears.

    >>> average_precision(["a", "x", "b"], {"a": 1, "b": 1})
    0.8333333333333333

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids, with a grade (any positive number).
    :return: the average precision, between 0 and 1; 0.0 if nothing is relevant.
    """
    hits = 0
    total = 0.0
    for rank, item in enumerate(ranked, start=1):
        if relevant.get(item, 0) > 0:
            hits += 1
            total += hits / rank
    count = sum(1 for g in relevant.values() if g > 0)
    return total / count if count else 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Return the normalized discounted cumulative gain of the top ``k``.

    Gains are discounted by ``log2(rank + 1)``, so a relevant item at rank 1 counts more than at rank 5,
    and the total is divided by that of a perfect ranking.

    >>> round(ndcg_at_k(["x", "a"], {"a": 1}, k=2), 4)
    0.6309

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids, with a grade (graded relevance is supported).
    :param k: the cut-off.
    :return: a number between 0 and 1; 0.0 if nothing is relevant.
    """
    gains = [relevant.get(item, 0) for item in ranked[:k]]
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    best = _dcg(ideal)
    return _dcg(gains) / best if best else 0.0


def precision_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Return the share of the top ``k`` that is relevant.

    >>> precision_at_k(["a", "x"], {"a": 1}, k=2)
    0.5

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids.
    :param k: the cut-off.
    :return: a number between 0 and 1.
    """
    return sum(1 for item in ranked[:k] if relevant.get(item, 0) > 0) / k


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Return the share of the relevant items found in the top ``k``.

    >>> recall_at_k(["a", "x"], {"a": 1, "b": 1}, k=2)
    0.5

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids.
    :param k: the cut-off.
    :return: a number between 0 and 1; 0.0 if nothing is relevant.
    """
    wanted = {item for item, grade in relevant.items() if grade > 0}
    return len(wanted.intersection(ranked[:k])) / len(wanted) if wanted else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, int]) -> float:
    """Return ``1 / rank`` of the first relevant item.

    >>> reciprocal_rank(["x", "a"], {"a": 1})
    0.5

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids.
    :return: the reciprocal rank; 0.0 if none was retrieved.
    """
    return next((1 / rank for rank, item in enumerate(ranked, start=1) if relevant.get(item, 0) > 0), 0.0)


@dataclass(frozen=True)
class Query:
    """Hold one benchmark question and the answers that count as right.

    :param id: the query's identifier.
    :param text: what the user types.
    :param relevant: the ids of the relevant items, with a grade (1 for relevant, higher for better).
    """

    id: str
    text: str
    relevant: dict[str, int]


@dataclass(frozen=True)
class Benchmark:
    """Hold a set of queries with known answers: a *golden set* to measure retrieval against.

    :param queries: the queries.
    """

    queries: tuple[Query, ...]

    @classmethod
    def load(cls, path: Path) -> Benchmark:
        """Read a benchmark from a JSON Lines file, one query per line.

        :param path: the file.
        :return: the benchmark.
        :raises ValueError: if a line is not a valid query.
        """
        queries = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                queries.append(
                    Query(str(data["id"]), str(data["text"]), {str(k): int(v) for k, v in data["relevant"].items()})
                )
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"{path}:{number}: not a valid query ({error})") from None
        return cls(tuple(queries))

    def save(self, path: Path) -> None:
        """Write the benchmark as JSON Lines.

        :param path: the file to write.
        """
        lines = (
            json.dumps({"id": q.id, "text": q.text, "relevant": q.relevant}, ensure_ascii=False) for q in self.queries
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def split(self, test_share: float = 0.3, seed: int = 0) -> tuple[Benchmark, Benchmark]:
        """Shuffle the queries and split them into a training part and a held-out test part.

        Fine-tuning must use only the training part; measuring on queries the model has seen is cheating.

        :param test_share: the fraction of queries to hold out; 0.3 by default.
        :param seed: the shuffle seed.
        :return: ``(train, test)``.
        """
        shuffled = list(self.queries)
        random.Random(seed).shuffle(shuffled)  # noqa: S311
        cut = max(1, round(len(shuffled) * test_share)) if shuffled else 0
        return Benchmark(tuple(shuffled[cut:])), Benchmark(tuple(shuffled[:cut]))


type SearchFunction = Callable[[str, int], list[str]]
"""Take a query and a count, and return that many ids, best first."""


@dataclass(frozen=True)
class Report:
    """Hold the averaged scores of one retrieval system over a benchmark.

    :param scores: the metric names (``recall@5``, ``mrr``...) with their means.
    :param per_query: each query's own scores, to find where a system fails.
    """

    scores: dict[str, float]
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)

    def format(self) -> str:
        """Render the scores as one aligned line.

        :return: text such as ``recall@5=0.80  mrr=0.65``.
        """
        return "  ".join(f"{name}={value:.3f}" for name, value in self.scores.items())


def evaluate(search: SearchFunction, benchmark: Benchmark, ks: Sequence[int] = (1, 5, 10)) -> Report:
    """Run every query through ``search`` and average the metrics.

    :param search: the system under test.
    :param benchmark: the golden set.
    :param ks: the cut-offs for recall, precision and nDCG.
    :return: the report.
    :raises ValueError: if the benchmark is empty or ``ks`` is.
    """
    if not benchmark.queries or not ks:
        raise ValueError("need at least one query and one cut-off")
    deepest = max(ks)
    per_query = {q.id: _score(search(q.text, deepest), q.relevant, ks) for q in benchmark.queries}
    names = next(iter(per_query.values())).keys()
    return Report({n: sum(s[n] for s in per_query.values()) / len(per_query) for n in names}, per_query)


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def _score(ranked: Sequence[str], relevant: Mapping[str, int], ks: Sequence[int]) -> dict[str, float]:
    scores = {"mrr": reciprocal_rank(ranked, relevant), "map": average_precision(ranked, relevant)}
    for k in ks:
        scores[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        scores[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
    return scores
```

## `src/minirag/llm.py`

```python
"""Talk to a language model through the OpenAI-compatible chat API that ``mlx_lm.server`` and others expose."""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


class LlmError(Exception):
    """Signal that the language model could not be reached or answered with something unusable."""


class Message(TypedDict):
    """Hold one chat message.

    :ivar role: who speaks.
    :ivar content: what they say.
    """

    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(Protocol):
    """Describe anything that can answer a chat: a local server, a remote API, or a test double."""

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return the model's reply to a conversation.

        :param messages: the conversation so far.
        :param temperature: 0 for the most predictable answer; higher for more varied ones.
        :param max_tokens: the longest reply to allow.
        :return: the reply text.
        :raises LlmError: if the model could not answer.
        """
        ...


class OpenAiChat:
    """Call ``POST {base_url}/chat/completions``, using only the standard library.

    Start a local model with, for example, ``mlx_lm.server --model mlx-community/Qwen3-4B-4bit``
    (it listens on port 8000 by default), then use the defaults.

    :param base_url: the API root; ``http://127.0.0.1:8000/v1`` by default.
    :param model: the model name to send; local servers use whatever model they loaded.
    :param api_key: a bearer token, if the server wants one; ``None`` by default.
    :param timeout: seconds to wait for a reply; 300 by default, because local models can be slow.
    :raises ValueError: if ``base_url`` is not an http or https URL.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "default",
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        if urllib.parse.urlparse(base_url).scheme not in {"http", "https"}:
            raise ValueError("base_url must be an http or https URL")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return the model's reply; see :class:`ChatModel`.

        :param messages: the conversation so far.
        :param temperature: the sampling temperature.
        :param max_tokens: the longest reply to allow.
        :return: the reply text.
        :raises LlmError: if the server is unreachable, answers with an error, or answers in an unexpected shape.
        """
        body = {"model": self.model, "messages": list(messages), "temperature": temperature, "max_tokens": max_tokens}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(  # noqa: S310 - the scheme is checked in __init__
            f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                data = json.load(response)
            return str(data["choices"][0]["message"]["content"])
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise LlmError(f"cannot reach {self.base_url}: {error}") from error
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LlmError(f"unexpected reply from {self.base_url}: {error}") from error


class ScriptedChat:
    """Answer from a script instead of a model: for tests, demos and offline work.

    >>> chat = ScriptedChat(["first", "second"])
    >>> chat.complete([{"role": "user", "content": "hi"}]), chat.complete([])
    ('first', 'second')

    :param replies: either a list of replies, handed out in order, or a function of the conversation.
    """

    def __init__(self, replies: Sequence[str] | Callable[[Sequence[Message]], str]) -> None:
        self._replies = replies
        self._next = 0
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:  # noqa: ARG002
        """Return the next scripted reply, and remember the conversation.

        :param messages: the conversation so far.
        :param temperature: ignored.
        :param max_tokens: ignored.
        :return: the reply.
        :raises LlmError: if a list of replies has run out.
        """
        self.calls.append(list(messages))
        if callable(self._replies):
            return self._replies(messages)
        if self._next >= len(self._replies):
            raise LlmError("the script has no more replies")
        reply = self._replies[self._next]
        self._next += 1
        return reply
```

## `src/minirag/rag.py`

```python
"""Answer questions from retrieved passages, and say which passages the answer rests on."""

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.llm import LlmError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.llm import ChatModel
    from minirag.llm import Message

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided. "
    "Cite the sources you use as [1], [2], and so on, right after the claim they support. "
    "If the sources do not contain the answer, reply exactly: I don't know based on the sources."
)
NO_ANSWER = "I don't know based on the sources."
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Passage:
    """Hold a retrievable piece of text.

    :param id: a stable identifier.
    :param title: a short label shown in citations.
    :param text: the passage itself.
    """

    id: str
    title: str
    text: str


class Retriever(Protocol):
    """Describe anything that finds passages for a question."""

    def retrieve(self, query: str, k: int) -> list[Passage]:
        """Return the ``k`` most relevant passages.

        :param query: the question.
        :param k: how many passages to return.
        :return: the passages, most relevant first.
        """
        ...


@dataclass(frozen=True)
class Answer:
    """Hold an answer with its evidence.

    :param text: what the model said.
    :param passages: the passages it was shown, in citation order ([1] is the first).
    :param cited: the numbers (starting at 1) of the passages the answer cites, in order of first mention.
    :param invalid: citation numbers that point at no passage: a sign of hallucination.
    """

    text: str
    passages: tuple[Passage, ...]
    cited: tuple[int, ...]
    invalid: tuple[int, ...]

    @property
    def cited_passages(self) -> list[Passage]:
        """Return the passages the answer actually cites.

        :return: the cited passages, in citation order.
        """
        return [self.passages[n - 1] for n in self.cited]


def build_messages(question: str, passages: Sequence[Passage]) -> list[Message]:
    """Build the prompt: instructions, the numbered sources, then the question.

    >>> msgs = build_messages("Who?", [Passage("a", "Ada", "Ada is a pilot.")])
    >>> "[1] Ada" in msgs[1]["content"]
    True

    :param question: the user's question.
    :param passages: the retrieved passages.
    :return: a system message and a user message.
    """
    sources = "\n\n".join(f"[{n}] {p.title}\n{p.text}" for n, p in enumerate(passages, start=1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
    ]


def parse_citations(text: str, count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Find the ``[n]`` citations in a text, and split them into valid and invalid.

    >>> parse_citations("A [2]. B [1][2]. C [9].", count=3)
    ((2, 1), (9,))

    :param text: the model's answer.
    :param count: how many passages were shown.
    :return: the valid numbers and the invalid numbers, each in order of first mention without repeats.
    """
    seen = dict.fromkeys(int(n) for n in _CITATION.findall(text))
    return tuple(n for n in seen if 1 <= n <= count), tuple(n for n in seen if not 1 <= n <= count)


class RagPipeline:
    """Retrieve, then generate: the whole of RAG in one small class.

    :param retriever: where passages come from.
    :param llm: the model that writes the answer.
    :param k: how many passages to show the model; 5 by default.
    """

    def __init__(self, retriever: Retriever, llm: ChatModel, k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def answer(self, question: str) -> Answer:
        """Answer a question from the retrieved passages.

        With no passages the model is not called at all: there is nothing to rest an answer on.

        :param question: the user's question.
        :return: the answer with its citations.
        :raises LlmError: if the model fails.
        """
        passages = tuple(self.retriever.retrieve(question, self.k))
        if not passages:
            return Answer(NO_ANSWER, (), (), ())
        text = self.llm.complete(build_messages(question, passages)).strip()
        cited, invalid = parse_citations(text, len(passages))
        return Answer(text, passages, cited, invalid)


def extract_json(text: str) -> object:
    r"""Pull the first JSON object out of a model's reply, which may wrap it in prose or code fences.

    >>> extract_json('Sure! ```json\\n{"ok": true}\\n``` Done.')
    {'ok': True}

    :param text: the reply.
    :return: the decoded value.
    :raises LlmError: if no valid JSON object is found.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise LlmError("no JSON object in the reply")
    try:
        return json.loads(text[start : end + 1])
    except ValueError as error:
        raise LlmError(f"invalid JSON in the reply: {error}") from error
```

## `src/minirag/ragmetrics.py`

```python
"""Measure a RAG answer for grounding, real citations and relevance to the question."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.rag import NO_ANSWER
from minirag.rag import extract_json
from minirag.vectors import cosine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.embedders import Embedder
    from minirag.llm import ChatModel
    from minirag.llm import Message
    from minirag.rag import Answer

JUDGE_PROMPT = (
    "You check an answer against numbered sources. List every factual claim in the answer, and for each say "
    'whether the sources support it. Reply with JSON only: {"claims": [{"claim": "...", "supported": true}]}.'
)


@dataclass(frozen=True)
class RagScores:
    """Hold the quality scores of one answer.

    :param faithfulness: the share of the answer's claims that the sources support; ``None`` if it made no claims.
    :param citation_validity: the share of citations that point at a real passage; ``None`` if there are none.
    :param relevance: the cosine similarity between question and answer.
    :param abstained: whether the model said it did not know.
    """

    faithfulness: float | None
    citation_validity: float | None
    relevance: float
    abstained: bool


def answer_relevance(embedder: Embedder, question: str, answer: str) -> float:
    """Return how close, in embedding space, an answer is to the question.

    A cheap proxy: an off-topic answer scores low. It cannot tell a right answer from a wrong one.

    :param embedder: the embedder to measure with.
    :param question: the question.
    :param answer: the answer text.
    :return: a cosine similarity.
    """
    return cosine(embedder.embed_queries([question])[0], embedder.embed_documents([answer])[0])


def citation_validity(answer: Answer) -> float | None:
    """Return the share of citations that refer to a passage that exists.

    >>> from minirag.rag import Answer, Passage
    >>> citation_validity(Answer("x [1] [5]", (Passage("a", "A", "t"),), (1,), (5,)))
    0.5

    :param answer: the answer.
    :return: a number between 0 and 1, or ``None`` if the answer cites nothing.
    """
    total = len(answer.cited) + len(answer.invalid)
    return len(answer.cited) / total if total else None


def faithfulness(judge: ChatModel, answer: Answer) -> float | None:
    """Ask a language model to check every claim of the answer against its sources ("LLM as a judge").

    :param judge: the model that judges; ideally not the one that answered.
    :param answer: the answer under test.
    :return: the share of supported claims, or ``None`` if the answer is an abstention or has no claims.
    :raises LlmError: if the judge's reply cannot be understood.
    """
    if answer.text == NO_ANSWER or not answer.passages:
        return None
    sources = "\n\n".join(f"[{n}] {p.text}" for n, p in enumerate(answer.passages, start=1))
    messages: list[Message] = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"Sources:\n{sources}\n\nAnswer:\n{answer.text}"},
    ]
    verdicts = _verdicts(extract_json(judge.complete(messages, max_tokens=1024)))
    return sum(verdicts) / len(verdicts) if verdicts else None


def score_answer(embedder: Embedder, question: str, answer: Answer, judge: ChatModel | None = None) -> RagScores:
    """Compute every RAG score for one answer.

    :param embedder: used for relevance.
    :param question: the question.
    :param answer: the answer.
    :param judge: the model for faithfulness; ``None`` skips that score.
    :return: the scores.
    :raises LlmError: if the judge's reply cannot be understood.
    """
    return RagScores(
        faithfulness=faithfulness(judge, answer) if judge else None,
        citation_validity=citation_validity(answer),
        relevance=answer_relevance(embedder, question, answer.text),
        abstained=answer.text == NO_ANSWER,
    )


def _verdicts(data: object) -> list[bool]:
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list):
        return []
    return [bool(c.get("supported")) for c in claims if isinstance(c, dict)]


def format_scores(scores: Sequence[RagScores]) -> str:
    """Summarize many answers' scores as one line of means.

    :param scores: the scores of several answers.
    :return: text such as ``faithfulness=0.90 citations=1.00 relevance=0.42 abstained=1/10``.
    """

    def mean(values: list[float]) -> str:
        return f"{sum(values) / len(values):.2f}" if values else "n/a"

    faith = [s.faithfulness for s in scores if s.faithfulness is not None]
    cites = [s.citation_validity for s in scores if s.citation_validity is not None]
    abstained = sum(s.abstained for s in scores)
    return (
        f"faithfulness={mean(faith)} citations={mean(cites)} "
        f"relevance={mean([s.relevance for s in scores])} abstained={abstained}/{len(scores)}"
    )


__all__ = [
    "JUDGE_PROMPT",
    "RagScores",
    "answer_relevance",
    "citation_validity",
    "faithfulness",
    "format_scores",
    "score_answer",
]
```

## `src/minirag/vault.py`

```python
"""Read and write character files: Markdown with a small front matter, tolerant of hand edits."""

import hashlib
import re
import uuid
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

SECTIONS = ("Goal", "Motivation", "Conflict", "Epiphany", "Arc", "Notes")
"""The Snowflake-method headings the app offers for a new character."""

_KEY_VALUE = re.compile(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$")
_HEADING = re.compile(r"^(#{1,2})\s+(.*?)\s*$")


@dataclass
class Character:
    """Hold one character bible entry.

    :param path: the file's path relative to the vault, with ``/`` separators.
    :param id: a stable identifier that survives renames; stored in the front matter.
    :param name: the character's name.
    :param role: the character's role in the story, such as ``protagonist``; may be empty.
    :param images: image paths relative to the file's folder.
    :param sections: heading to text, in file order; the headings are free, the Snowflake ones are in :data:`SECTIONS`.
    :param extra: front matter keys the app does not know, kept as written so that saving never drops them.
    """

    path: str
    id: str
    name: str
    role: str = ""
    images: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Return everything the character says about itself, as plain text.

        :return: the sections joined under their headings.
        """
        return "\n\n".join(f"{heading}: {body}" for heading, body in self.sections.items() if body)


@dataclass(frozen=True)
class Parsed:
    """Hold the result of reading a file.

    :param character: what could be read; always present, even from a broken file.
    :param problems: things the reader had to ignore or guess, for the user to look at.
    """

    character: Character
    problems: tuple[str, ...] = ()


def content_hash(data: bytes) -> str:
    """Return a short fingerprint of a file's bytes, to tell whether it changed.

    :param data: the file's content.
    :return: a hexadecimal digest.
    """
    return hashlib.sha256(data).hexdigest()[:16]


def parse(text: str, path: str) -> Parsed:
    r"""Read a character file, leniently.

    Anything unreadable is reported in ``problems`` and skipped; the rest is kept.
    A file without front matter, without a name, or with odd lines is still a character.

    >>> p = parse("---\\nname: Ada\\nrole: pilot\\n---\\n## Goal\\nFly.\\n", "ada.md")
    >>> (p.character.name, p.character.role, p.character.sections)
    ('Ada', 'pilot', {'Goal': 'Fly.'})

    :param text: the file's content.
    :param path: its path relative to the vault.
    :return: the character and the problems found.
    """
    problems: list[str] = []
    front, body = _split_front_matter(text, problems)
    fields = _read_front_matter(front, problems)
    heading, sections = _read_body(body)
    name = fields.pop("name", "") or heading or Path(path).stem.replace("-", " ").replace("_", " ").title()
    identifier = fields.pop("id", "") or f"path:{path}"
    role = fields.pop("role", "")
    images = _read_list(fields.pop("images", ""))
    return Parsed(Character(path, identifier, name, role, images, sections, fields), tuple(problems))


def render(character: Character) -> str:
    """Write a character as a Markdown file.

    Reading the result back with :func:`parse` gives the same character.

    :param character: the character.
    :return: the file's content.
    """
    lines = ["---", f"id: {character.id}", f"name: {character.name}"]
    if character.role:
        lines.append(f"role: {character.role}")
    if character.images:
        lines.append(f"images: [{', '.join(character.images)}]")
    lines += [f"{key}: {value}" for key, value in character.extra.items()]
    lines += ["---", "", f"# {character.name}", ""]
    for heading, body in character.sections.items():
        lines += [f"## {heading}", body, ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def new_character(path: str, name: str, role: str = "") -> Character:
    """Make an empty character with a fresh identifier and the Snowflake sections.

    :param path: the file's path relative to the vault.
    :param name: the character's name.
    :param role: the character's role; empty by default.
    :return: the character.
    """
    return Character(path, uuid.uuid4().hex, name, role, sections=dict.fromkeys(SECTIONS, ""))


def scan(folder: Path) -> dict[str, Path]:
    """List the Markdown files of a vault, skipping hidden folders.

    :param folder: the vault's root.
    :return: relative path (with ``/``) to absolute path, sorted.
    """
    found = {
        p.relative_to(folder).as_posix(): p
        for p in folder.rglob("*.md")
        if not any(part.startswith(".") for part in p.relative_to(folder).parts)
    }
    return dict(sorted(found.items()))


def _read_body(body: str) -> tuple[str, dict[str, str]]:
    """Return the ``#`` title and the ``##`` sections; text before the first section is called ``Introduction``."""
    title = ""
    sections: dict[str, list[str]] = {}
    current = "Introduction"
    for line in body.splitlines():
        match = _HEADING.match(line)
        if match and len(match.group(1)) == 1:
            title = title or match.group(2)
        elif match:
            current = match.group(2)
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return title, {
        h: "\n".join(lines).strip() for h, lines in sections.items() if h != "Introduction" or "".join(lines).strip()
    }


def _read_front_matter(front: str, problems: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    last = ""
    for number, line in enumerate(front.splitlines(), start=1):
        match = _KEY_VALUE.match(line)
        if not line.strip():
            continue
        if match:
            last = (
                match.group(1).lower() if match.group(1).lower() in {"id", "name", "role", "images"} else match.group(1)
            )
            fields[last] = match.group(2).strip()
        elif line.lstrip().startswith("- ") and last:
            fields[last] = (fields[last] + ", " if fields[last] else "") + line.lstrip()[2:].strip()
        else:
            problems.append(f"front matter line {number} ignored: {line.strip()!r}")
    return fields


def _read_list(value: str) -> list[str]:
    return [item.strip().strip("\"'") for item in value.strip("[]").split(",") if item.strip()]


def _split_front_matter(text: str, problems: list[str]) -> tuple[str, str]:
    text = text.lstrip("﻿")
    if not text.startswith("---"):
        return "", text
    lines = text.splitlines()
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "\n".join(lines[1:i]), "\n".join(lines[i + 1 :])
    problems.append("front matter is not closed with '---'; the whole file is read as text")
    return "", "\n".join(lines[1:])


def iter_images(character: Character, folder: Path) -> Iterator[Path]:
    """Yield the character's image files that exist.

    :param character: the character.
    :param folder: the vault's root.
    :return: an iterator over absolute paths.
    """
    base = (folder / character.path).parent
    for image in character.images:
        candidate = base / image
        if candidate.is_file():
            yield candidate
```

## `src/minirag/demo.py`

```python
"""Provide a small invented cast and a golden set of questions about it, so everything can be tried at once.

Two contradictions are planted on purpose, for the consistency check to find: Ada is said to live alone
and never leave the island but also to visit the village market, and Marek is said to have no friends
while Ines calls him her closest friend.
"""

from typing import TYPE_CHECKING

from minirag.metrics import Benchmark
from minirag.metrics import Query
from minirag.vault import Character
from minirag.vault import render

if TYPE_CHECKING:
    from pathlib import Path

type Entry = tuple[str, str, dict[str, str]]

CAST: dict[str, Entry] = {
    "ada-vale.md": (
        "Ada Vale",
        "protagonist",
        {
            "Goal": "Keep the lighthouse burning every night, whatever the weather.",
            "Motivation": "Her younger brother drowned on a stormy night when the light failed. She blames herself.",
            "Conflict": "The harbour board wants to replace her with an automatic lamp. She fears the sea and the village.",
            "Arc": "She learns to forgive the sea and to leave the island.",
            "Notes": "Ada lives alone and never leaves the island. Every Sunday she walks to the village market.",
        },
    ),
    "marek-holt.md": (
        "Marek Holt",
        "antagonist",
        {
            "Goal": "Automate the lighthouse so the land can be sold to a shipping company.",
            "Motivation": "He grew up poor and is determined never to be poor again. He takes bribes from smugglers.",
            "Conflict": "Ada refuses to leave, and a journalist is asking questions about the harbour accounts.",
            "Notes": "Marek has no friends and trusts no one.",
        },
    ),
    "ines-calloway.md": (
        "Ines Calloway",
        "ally",
        {
            "Goal": "Open a clinic in the village for the families who cannot pay.",
            "Motivation": "A former army surgeon, haunted by a battlefield mistake that cost a young soldier his life.",
            "Notes": "Her closest friend is Marek Holt, who once paid for her medical books.",
        },
    ),
    "tobias-wren.md": (
        "Tobias Wren",
        "catalyst",
        {
            "Goal": "Find his mother, who left the port town when he was three.",
            "Motivation": "A twelve-year-old orphan and pickpocket who stowed away on a cargo ship.",
            "Conflict": "Ada takes him in, but he keeps stealing from her.",
        },
    ),
    "noor-farouk.md": (
        "Captain Noor Farouk",
        "foil",
        {
            "Goal": "One last smuggling voyage to clear her debts.",
            "Motivation": "She owes a dangerous lender far more money than the ship is worth.",
            "Conflict": "Marek controls the harbour fees, and she cannot sail without paying him.",
        },
    ),
    "father-anselm.md": (
        "Father Anselm",
        "mentor",
        {
            "Goal": "Keep the village together through the hard winter.",
            "Motivation": "He lost his faith years ago and hides it from his congregation.",
            "Epiphany": "He realizes that caring for people matters more than believing.",
        },
    ),
    "lysa-brandt.md": (
        "Lysa Brandt",
        "investigator",
        {
            "Goal": "Write an exposé on corruption at the harbour and make her name.",
            "Motivation": "A reporter from the city who was passed over for a promotion.",
            "Conflict": "No one in the village will talk to an outsider.",
        },
    ),
    "old-bram.md": (
        "Old Bram",
        "keeper of secrets",
        {
            "Goal": "Tell the truth about the night of the storm before he dies.",
            "Motivation": "An elderly retired fisherman and storyteller. He saw what really happened the night Ada's brother drowned.",
            "Conflict": "The truth would shame the harbour board.",
        },
    ),
}

QUESTIONS: tuple[tuple[str, str, dict[str, int]], ...] = (
    ("q01", "who feels guilty about a drowned sibling", {"ada-vale.md": 1}),
    ("q02", "character secretly doubting their religion", {"father-anselm.md": 1}),
    ("q03", "who takes bribes", {"marek-holt.md": 1}),
    ("q04", "an orphan looking for their mother", {"tobias-wren.md": 1}),
    ("q05", "a doctor haunted by a mistake in war", {"ines-calloway.md": 1}),
    ("q06", "who is deep in debt", {"noor-farouk.md": 1}),
    ("q07", "reporter investigating corruption", {"lysa-brandt.md": 2, "marek-holt.md": 1}),
    ("q08", "who knows the truth about the night of the storm", {"old-bram.md": 2, "ada-vale.md": 1}),
    ("q09", "who wants to automate the lighthouse", {"marek-holt.md": 2, "ada-vale.md": 1}),
    ("q10", "smuggling", {"noor-farouk.md": 2, "marek-holt.md": 1}),
    ("q11", "elderly storyteller", {"old-bram.md": 1}),
    ("q12", "a young thief", {"tobias-wren.md": 1}),
    ("q13", "who is afraid of the sea", {"ada-vale.md": 1}),
    ("q14", "someone who lost faith but hides it", {"father-anselm.md": 1}),
)


def benchmark() -> Benchmark:
    """Return the golden set for the demo cast.

    :return: fourteen queries, some worded like the text and some only meaning the same.
    """
    return Benchmark(tuple(Query(i, text, dict(rel)) for i, text, rel in QUESTIONS))


def write_demo(folder: Path) -> list[Path]:
    """Write the demo cast as Markdown files, and the golden set as ``benchmark.jsonl``.

    :param folder: where to write; created if missing.
    :return: the files written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for path, (name, role, sections) in CAST.items():
        character = Character(path, f"demo-{path.removesuffix('.md')}", name, role, sections=dict(sections))
        target = folder / path
        target.write_text(render(character), encoding="utf-8")
        written.append(target)
    benchmark().save(folder / "benchmark.jsonl")
    return [*written, folder / "benchmark.jsonl"]
```

## `src/minirag/bible.py`

```python
"""Serve the character bible: keep a folder of Markdown files and a minidb index of them in step, and search it."""

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Literal

from minidb.schema import Column
from minidb.schema import ForeignKey
from minidb.storage import Storage
from minidb.types import Blob
from minidb.types import Integer
from minidb.types import Text

from minirag import vault
from minirag.bm25 import Bm25Index
from minirag.castmap import cluster
from minirag.castmap import project
from minirag.fusion import reciprocal_rank_fusion
from minirag.rag import Passage
from minirag.rag import RagPipeline
from minirag.store import VectorDatabase
from minirag.text import chunk_sentences
from minirag.vector_type import VectorType
from minirag.vectors import cosine
from minirag.vectors import mean
from minirag.vectors import normalize

if TYPE_CHECKING:
    from pathlib import Path

    from minirag.embedders import Embedder
    from minirag.llm import ChatModel
    from minirag.rag import Answer
    from minirag.vectors import Vector

type Mode = Literal["semantic", "keyword", "hybrid"]
MAX_PORTRAIT_BYTES = 5_000_000


@dataclass(frozen=True)
class SearchHit:
    """Hold one matching chunk of one character.

    :param chunk_id: the chunk's rowid in the ``chunks`` table.
    :param path: the character's file.
    :param name: the character's name.
    :param section: the heading the chunk sits under.
    :param text: the chunk's text.
    :param score: the ranking score (comparable only within one search).
    """

    chunk_id: int
    path: str
    name: str
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class Similar:
    """Hold a character that resembles another.

    :param path: the character's file.
    :param name: the character's name.
    :param score: the cosine similarity of the two characters' centroids.
    """

    path: str
    name: str
    score: float


@dataclass(frozen=True)
class MapPoint:
    """Hold a character's place on the cast map.

    :param path: the character's file.
    :param name: the character's name.
    :param x: the horizontal position.
    :param y: the vertical position.
    :param group: the cluster the character belongs to.
    """

    path: str
    name: str
    x: float
    y: float
    group: int


@dataclass
class SyncReport:
    """Hold what a sync did.

    :param added: files indexed for the first time.
    :param changed: files re-indexed because their content changed.
    :param removed: files dropped from the index because they are gone.
    :param problems: per file, the things the reader had to ignore.
    """

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    problems: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def unchanged(self) -> bool:
        """Tell whether the sync found nothing to do.

        :return: ``True`` if nothing was added, changed or removed.
        """
        return not (self.added or self.changed or self.removed)


class CharacterBible:
    """Index a folder of character files, and answer questions about the cast.

    The folder is the source of truth: files can be edited by hand, and :meth:`sync` brings the index
    back in step. The index is disposable; delete it and a sync rebuilds it.

    :param folder: the vault: a folder of ``.md`` files.
    :param embedder: turns text into vectors.
    :param llm: the model used to answer questions; ``None`` if there is none (search still works).
    :param state_dir: where to keep the index between runs; ``None`` keeps it in memory.
    :param index_kind: ``"hnsw"`` (approximate, fast), ``"flat"`` (exact) or ``"none"`` (compare with every row).
    :param max_words: the most words in a chunk.
    :param context: whether each chunk is embedded with the character's name and heading in front.
    """

    def __init__(
        self,
        folder: Path,
        embedder: Embedder,
        *,
        llm: ChatModel | None = None,
        state_dir: Path | None = None,
        index_kind: str = "hnsw",
        max_words: int = 80,
        context: bool = True,
    ) -> None:
        self.folder = folder
        self.embedder = embedder
        self.llm = llm
        self.max_words = max_words
        self.context = context
        self.db = VectorDatabase()
        self._create_tables(index_kind)
        if state_dir is not None:
            self.db.attach(Storage(state_dir / embedder.name, sync=False))
        self.lexical = Bm25Index[int]()
        self.names: dict[str, str] = {}
        self._centroids: dict[str, Vector] | None = None
        self._rebuild_derived()

    def ask(self, question: str, k: int = 5) -> Answer:
        """Answer a question about the cast from the character files, citing them.

        :param question: the question.
        :param k: how many chunks to show the model.
        :return: the answer and its evidence.
        :raises RuntimeError: if the bible was made without a language model.
        :raises LlmError: if the model fails.
        """
        if self.llm is None:
            raise RuntimeError("no language model: pass llm= to CharacterBible")
        return RagPipeline(_ChunkRetriever(self), self.llm, k).answer(question)

    def cast_map(self, groups: int = 3) -> list[MapPoint]:
        """Place every character on a 2-D map and group similar ones.

        :param groups: how many clusters to form.
        :return: one point per character.
        """
        centroids = self._character_vectors()
        paths = list(centroids)
        vectors = [centroids[p] for p in paths]
        labels = cluster(vectors, groups)
        return [
            MapPoint(p, self.names[p], x, y, g) for p, (x, y), g in zip(paths, project(vectors), labels, strict=True)
        ]

    def character(self, path: str) -> vault.Character:
        """Read a character from its file.

        :param path: the file's path relative to the vault.
        :return: the character.
        :raises FileNotFoundError: if there is no such file.
        """
        return vault.parse((self.folder / path).read_text(encoding="utf-8"), path).character

    def duplicates(self, threshold: float = 0.8) -> list[tuple[Similar, Similar]]:
        """Find pairs of characters so alike that one may be a copy of the other.

        :param threshold: the least centroid similarity to report.
        :return: pairs, most alike first; each pair appears once.
        """
        centroids = self._character_vectors()
        paths = list(centroids)
        pairs = [(cosine(centroids[a], centroids[b]), a, b) for i, a in enumerate(paths) for b in paths[i + 1 :]]
        pairs.sort(reverse=True)
        return [
            (Similar(a, self.names[a], score), Similar(b, self.names[b], score))
            for score, a, b in pairs
            if score >= threshold
        ]

    def paths(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[str]:
        """Return the files of the ``k`` best-matching characters, best first.

        This is the function that benchmarks measure.

        :param query: the query.
        :param k: how many characters to return.
        :param mode: how to match.
        :return: file paths, without repeats.
        """
        ordered = dict.fromkeys(hit.path for hit in self.search(query, k * 4, mode))
        return list(ordered)[:k]

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[SearchHit]:
        """Return the ``k`` best-matching chunks.

        :param query: what to look for.
        :param k: how many chunks to return.
        :param mode: ``"semantic"`` (by meaning), ``"keyword"`` (BM25) or ``"hybrid"`` (both, fused).
        :return: the hits, best first.
        """
        pool = max(k * 4, 20)
        semantic = self._semantic(query, pool) if mode != "keyword" else []
        keyword = self.lexical.search(query, pool) if mode != "semantic" else []
        if mode == "hybrid":
            ranked = reciprocal_rank_fusion([[i for i, _ in semantic], [i for i, _ in keyword]])
        else:
            ranked = semantic or keyword
        return [self._hit(chunk_id, score) for chunk_id, score in ranked[:k]]

    def similar(self, path: str, k: int = 5) -> list[Similar]:
        """Find the characters most like one character.

        :param path: the character's file.
        :param k: how many to return.
        :return: the most similar other characters, most similar first.
        :raises KeyError: if the character is not indexed.
        """
        centroids = self._character_vectors()
        mine = centroids[path]
        scored = sorted(((cosine(mine, v), p) for p, v in centroids.items() if p != path), reverse=True)
        return [Similar(p, self.names[p], score) for score, p in scored[:k]]

    def sync(self) -> SyncReport:
        """Bring the index in step with the files: add new ones, re-index edited ones, drop deleted ones.

        :return: what was done, and what could not be read cleanly.
        """
        report = SyncReport()
        files = vault.scan(self.folder)
        known = {str(row["path"]): str(row["hash"]) for row in self.db.select("characters")}
        for path in sorted(set(known) - set(files)):
            self._forget(path)
            report.removed.append(path)
        for path, file in files.items():
            data = file.read_bytes()
            digest = vault.content_hash(data)
            if known.get(path) != digest:
                (report.changed if path in known else report.added).append(path)
                self._index_file(path, data.decode("utf-8", errors="replace"), digest, report)
        self._centroids = None
        return report

    def _character_vectors(self) -> dict[str, Vector]:
        if self._centroids is None:
            by_path: dict[str, list[Vector]] = {}
            for row in self.db.select("chunks"):
                by_path.setdefault(str(row["path"]), []).append(row["vec"])  # type: ignore[arg-type]
            self._centroids = {p: normalize(mean(vs)) for p, vs in by_path.items()}
        return self._centroids

    def _chunks_of(self, character: vault.Character) -> list[tuple[str, str]]:
        """Return ``(section, text)`` for every chunk of a character."""
        return [
            (heading, piece)
            for heading, body in character.sections.items()
            for piece in chunk_sentences(body, max_words=self.max_words)
        ]

    def _create_tables(self, index_kind: str) -> None:
        self.db.create_table(
            "characters",
            [
                Column("path", Text(), nullable=False),
                Column("name", Text(), nullable=False),
                Column("role", Text()),
                Column("hash", Text(), nullable=False),
                Column("portrait", Blob(max_size=MAX_PORTRAIT_BYTES)),
            ],
            primary_key="path",
        )
        self.db.create_table(
            "chunks",
            [
                Column("path", Text(), nullable=False),
                Column("section", Text(), nullable=False),
                Column("position", Integer(min=0), nullable=False),
                Column("text", Text(), nullable=False),
                Column("vec", VectorType(self.embedder.dim), nullable=False),
            ],
            foreign_keys=[ForeignKey(("path",), "characters", ("path",), on_delete="cascade")],
        )
        if index_kind != "none":
            self.db.table("chunks").create_index("chunks_vec", ["vec"], kind=index_kind)
        self.db.table("chunks").create_index("chunks_path", ["path"], kind="hash")

    def _forget(self, path: str) -> None:
        for chunk_id in self.db.table("chunks").lookup({"path": path}):
            self.lexical.remove(chunk_id)
        self.db.delete("characters", {"path": path})  # the foreign key cascades to the chunks
        self.names.pop(path, None)

    def _hit(self, chunk_id: int, score: float) -> SearchHit:
        row = self.db.get("chunks", chunk_id)
        assert row is not None
        path = str(row["path"])
        return SearchHit(chunk_id, path, self.names[path], str(row["section"]), str(row["text"]), score)

    def _index_file(self, path: str, text: str, digest: str, report: SyncReport) -> None:
        if self.db.table("characters").lookup({"path": path}):
            self._forget(path)
        parsed = vault.parse(text, path)
        character = parsed.character
        if parsed.problems:
            report.problems[path] = parsed.problems
        portrait = next(iter(vault.iter_images(character, self.folder)), None)
        data = portrait.read_bytes() if portrait and portrait.stat().st_size <= MAX_PORTRAIT_BYTES else None
        self.db.insert(
            "characters",
            {"path": path, "name": character.name, "role": character.role, "hash": digest, "portrait": data},
        )
        self.names[path] = character.name
        self._index_chunks(character)

    def _index_chunks(self, character: vault.Character) -> None:
        chunks = self._chunks_of(character)
        prefixes = [f"{character.name}. {heading}. " if self.context else "" for heading, _ in chunks]
        vectors = self.embedder.embed_documents(
            [prefix + text for prefix, (_, text) in zip(prefixes, chunks, strict=True)]
        )
        for position, ((heading, text), vector) in enumerate(zip(chunks, vectors, strict=True)):
            chunk_id = self.db.insert(
                "chunks",
                {"path": character.path, "section": heading, "position": position, "text": text, "vec": vector},
            )
            self.lexical.add(chunk_id, f"{character.name} {heading} {text}")

    def _rebuild_derived(self) -> None:
        """Rebuild what is not stored: the keyword index and the names, from the stored rows."""
        self.names = {str(r["path"]): str(r["name"]) for r in self.db.select("characters")}
        for chunk_id, row in self.db.table("chunks").rows.items():
            self.lexical.add(chunk_id, f"{self.names[str(row['path'])]} {row['section']} {row['text']}")

    def _semantic(self, query: str, k: int) -> list[tuple[int, float]]:
        vector = self.embedder.embed_queries([query])[0]
        return [(hit.rowid, hit.score) for hit in self.db.nearest("chunks", "vec", vector, k)]


class _ChunkRetriever:
    """Adapt a :class:`CharacterBible` to the :class:`~minirag.rag.Retriever` protocol."""

    def __init__(self, bible: CharacterBible) -> None:
        self.bible = bible

    def retrieve(self, query: str, k: int) -> list[Passage]:
        """Return the best chunks as passages titled ``Name · Section``.

        :param query: the question.
        :param k: how many passages.
        :return: the passages.
        """
        return [Passage(str(h.chunk_id), f"{h.name} · {h.section}", h.text) for h in self.bible.search(query, k)]
```

## `src/minirag/castmap.py`

```python
"""Draw the cast as a map: project vectors to two dimensions, and group them into clusters, in pure Python."""

import math
import random
from typing import TYPE_CHECKING

from minirag.vectors import dot
from minirag.vectors import mean
from minirag.vectors import normalize

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.vectors import Vector

type Point = tuple[float, float]


def cluster(vectors: Sequence[Vector], k: int, *, seed: int = 0, rounds: int = 25) -> list[int]:
    """Group unit vectors into ``k`` clusters with k-means, comparing by cosine.

    >>> cluster([(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], k=2)[0] == cluster(
    ...     [(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], k=2
    ... )[1]
    True

    :param vectors: the vectors to group.
    :param k: the number of clusters; reduced to the number of vectors if larger.
    :param seed: the seed for choosing the first centres.
    :param rounds: the most iterations to run.
    :return: the cluster number of every vector.
    :raises ValueError: if ``k`` is less than 1.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    k = min(k, len(vectors))
    if not vectors:
        return []
    centres = [vectors[i] for i in random.Random(seed).sample(range(len(vectors)), k)]  # noqa: S311
    labels = [0] * len(vectors)
    for _ in range(rounds):
        new = [max(range(k), key=lambda c, v=v: dot(v, centres[c])) for v in vectors]
        if new == labels and _ > 0:
            break
        labels = new
        centres = _update(vectors, labels, centres)
    return labels


def project(vectors: Sequence[Vector], *, iterations: int = 60) -> list[Point]:
    """Project vectors onto their two directions of greatest spread (PCA, by power iteration).

    Nearby points on the map were nearby in the original space, though flattening always loses some distance.

    :param vectors: at least two vectors of the same length.
    :param iterations: how many power-iteration steps to run per axis.
    :return: one ``(x, y)`` per vector; all ``(0, 0)`` if there is no spread.
    """
    if len(vectors) < 2:
        return [(0.0, 0.0)] * len(vectors)
    centre = mean(vectors)
    rows = [tuple(a - b for a, b in zip(v, centre, strict=True)) for v in vectors]
    first = _axis(rows, iterations, [])
    second = _axis(rows, iterations, [first])
    return [(dot(r, first), dot(r, second)) for r in rows]


def _axis(rows: Sequence[Vector], iterations: int, taken: list[Vector]) -> Vector:
    """Find the direction of greatest variance orthogonal to the axes in ``taken``."""
    axis = _orthogonal(tuple(1.0 / (i + 1) for i in range(len(rows[0]))), taken)
    for _ in range(iterations):
        scores = [dot(r, axis) for r in rows]
        step = tuple(math.fsum(s * r[i] for s, r in zip(scores, rows, strict=True)) for i in range(len(axis)))
        step = _orthogonal(step, taken)
        if not any(step):
            return axis
        axis = normalize(step)
    return axis


def _orthogonal(vector: Vector, taken: Sequence[Vector]) -> Vector:
    for other in taken:
        weight = dot(vector, other)
        vector = tuple(a - weight * b for a, b in zip(vector, other, strict=True))
    return vector


def _update(vectors: Sequence[Vector], labels: Sequence[int], centres: list[Vector]) -> list[Vector]:
    updated = []
    for c, old in enumerate(centres):
        members = [v for v, label in zip(vectors, labels, strict=True) if label == c]
        updated.append(normalize(mean(members)) if members and any(mean(members)) else old)
    return updated
```

## `src/minirag/consistency.py`

```python
"""Check a cast for contradictions with a language model: within one character, and between characters."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.rag import extract_json

if TYPE_CHECKING:
    from minirag.bible import CharacterBible
    from minirag.llm import ChatModel
    from minirag.llm import Message
    from minirag.vault import Character

REPLY_FORMAT = (
    'Reply with JSON only: {"issues": [{"description": "...", "quotes": ["exact words from the text", "..."]}]}. '
    'If there is no contradiction reply {"issues": []}. Report only real contradictions, not missing information.'
)
ONE_PROMPT = (
    "You proofread a character bible for a novel. Find statements about the character that contradict each other. "
)
PAIR_PROMPT = (
    "You proofread a character bible for a novel. Find statements in the two entries that contradict each other "
    "(for example about their relationship, history or traits). "
)


@dataclass(frozen=True)
class Issue:
    """Hold one contradiction.

    :param characters: the files involved: one for a self-contradiction, two for a clash between characters.
    :param description: what clashes with what.
    :param quotes: the words in the text that clash.
    """

    characters: tuple[str, ...]
    description: str
    quotes: tuple[str, ...]


def check_all(llm: ChatModel, bible: CharacterBible) -> list[Issue]:
    """Run both checks over the whole cast.

    :param llm: the model that proofreads.
    :param bible: the cast.
    :return: every issue found.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    issues: list[Issue] = []
    for path in bible.names:
        issues += check_character(llm, bible.character(path))
    for a, b in related_pairs(bible):
        issues += check_pair(llm, bible.character(a), bible.character(b))
    return issues


def check_character(llm: ChatModel, character: Character) -> list[Issue]:
    """Look for statements within one character that contradict each other.

    :param llm: the model that proofreads.
    :param character: the character.
    :return: the issues found.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    messages: list[Message] = [
        {"role": "system", "content": ONE_PROMPT + REPLY_FORMAT},
        {"role": "user", "content": f"# {character.name}\n\n{character.text}"},
    ]
    return _issues(llm, messages, (character.path,))


def check_pair(llm: ChatModel, first: Character, second: Character) -> list[Issue]:
    """Look for statements in two characters that contradict each other.

    :param llm: the model that proofreads.
    :param first: one character.
    :param second: the other.
    :return: the issues found.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    entries = f"# {first.name}\n\n{first.text}\n\n# {second.name}\n\n{second.text}"
    messages: list[Message] = [
        {"role": "system", "content": PAIR_PROMPT + REPLY_FORMAT},
        {"role": "user", "content": entries},
    ]
    return _issues(llm, messages, (first.path, second.path))


def related_pairs(bible: CharacterBible) -> list[tuple[str, str]]:
    """Find the pairs of characters where one's file mentions the other by name.

    Checking every pair would grow with the square of the cast; characters who never mention each
    other rarely contradict each other, so a name mention is a cheap filter.

    :param bible: the cast.
    :return: each related pair once, in file order.
    """
    texts = {path: bible.character(path).text for path in bible.names}
    pairs: list[tuple[str, str]] = []
    paths = list(texts)
    for i, a in enumerate(paths):
        for b in paths[i + 1 :]:
            if _mentions(texts[a], bible.names[b]) or _mentions(texts[b], bible.names[a]):
                pairs.append((a, b))  # noqa: PERF401 - the condition spans two directions
    return pairs


def _issues(llm: ChatModel, messages: list[Message], paths: tuple[str, ...]) -> list[Issue]:
    data = extract_json(llm.complete(messages, max_tokens=1024))
    found = data.get("issues") if isinstance(data, dict) else None
    if not isinstance(found, list):
        return []
    return [
        Issue(paths, str(item.get("description", "")), tuple(str(q) for q in item.get("quotes", [])))
        for item in found
        if isinstance(item, dict) and item.get("description")
    ]


def _mentions(text: str, name: str) -> bool:
    """Tell whether ``text`` mentions ``name`` in full, or by its first or last word."""
    words = [name, *name.split()]
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words if len(w) > 2)
```

## `src/minirag/tuning.py`

```python
"""Compare retrieval settings systematically: sweep a grid of parameters and rank the results."""

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.metrics import evaluate

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from minirag.metrics import Benchmark
    from minirag.metrics import Report
    from minirag.metrics import SearchFunction


@dataclass(frozen=True)
class Trial:
    """Hold one configuration and how it scored.

    :param params: the parameter values used.
    :param report: the scores on the benchmark.
    """

    params: dict[str, object]
    report: Report


def best(trials: Sequence[Trial], metric: str) -> Trial:
    """Return the trial with the highest score on ``metric``; the first one wins ties.

    :param trials: at least one trial.
    :param metric: a metric name such as ``ndcg@5``.
    :return: the best trial.
    :raises ValueError: if there are no trials.
    """
    if not trials:
        raise ValueError("no trials")
    return max(trials, key=lambda trial: trial.report.scores[metric])


def format_table(trials: Sequence[Trial], metrics: Sequence[str]) -> str:
    """Render trials as a text table, best first by the first metric.

    :param trials: the trials.
    :param metrics: the metric names to show; the first one orders the rows.
    :return: a table with one row per trial.
    """
    rows = sorted(trials, key=lambda t: t.report.scores[metrics[0]], reverse=True)
    lines = [f"{'configuration':<44}" + "".join(f"{m:>12}" for m in metrics)]
    lines += [
        f"{', '.join(f'{k}={v}' for k, v in t.params.items()):<44}"
        + "".join(f"{t.report.scores[m]:>12.3f}" for m in metrics)
        for t in rows
    ]
    return "\n".join(lines)


def sweep(
    grid: Mapping[str, Sequence[object]],
    build: Callable[..., SearchFunction],
    benchmark: Benchmark,
    ks: Sequence[int] = (1, 5),
) -> list[Trial]:
    """Try every combination of the parameter values, and measure each on the benchmark.

    :param grid: each parameter's name and the values to try.
    :param build: makes a search function from one value per parameter, as keyword arguments.
    :param benchmark: the golden set.
    :param ks: the cut-offs to measure.
    :return: one trial per combination, in grid order.
    """
    names = list(grid)
    return [
        Trial(
            dict(zip(names, values, strict=True)),
            evaluate(build(**dict(zip(names, values, strict=True))), benchmark, ks),
        )
        for values in itertools.product(*grid.values())
    ]
```

## `src/minirag/finetune.py`

```python
"""Prepare training pairs and build the command that fine-tunes an embedding model with mlx-embeddings-lora."""

import json
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from minirag.bible import CharacterBible
    from minirag.metrics import Benchmark


@dataclass(frozen=True)
class Pair:
    """Hold one training example for contrastive learning.

    :param anchor: the query.
    :param positive: a passage that answers it.
    :param negative: a passage that looks relevant but is not (a *hard negative*); ``None`` to let training
        use the other examples of the batch as negatives.
    """

    anchor: str
    positive: str
    negative: str | None = None


def make_pairs(train: Benchmark, bible: CharacterBible, *, hard_negatives: bool = True) -> list[Pair]:
    """Turn golden-set queries into training pairs, using the bible's own chunks.

    The positive is the best-ranked chunk of a relevant character; the hard negative is the best-ranked
    chunk of a character that is *not* relevant. Pass only the training part of a split, never the test part.

    :param train: the training queries.
    :param bible: the indexed cast.
    :param hard_negatives: whether to add a hard negative to each pair.
    :return: the pairs; queries whose relevant characters have no chunk are skipped.
    """
    pairs = []
    for query in train.queries:
        hits = bible.search(query.text, 30, "semantic")
        positive = next((h.text for h in hits if query.relevant.get(h.path, 0) > 0), None)
        negative = next((h.text for h in hits if query.relevant.get(h.path, 0) <= 0), None) if hard_negatives else None
        if positive:
            pairs.append(Pair(query.text, positive, negative))
    return pairs


def train_command(
    model: str,
    data_dir: Path,
    adapter_path: Path,
    *,
    iters: int = 600,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
) -> list[str]:
    """Build the ``mlx_embeddings_lora.train`` command line.

    The flags are those documented on the package's PyPI page; run ``--help`` on your installed version to confirm them.

    :param model: the embedding model to start from.
    :param data_dir: the folder holding ``train.jsonl`` and ``valid.jsonl``.
    :param adapter_path: where to save the trained adapter.
    :param iters: the number of training steps.
    :param batch_size: examples per step; the other examples of a batch serve as negatives.
    :param learning_rate: the step size.
    :return: the argument list.
    """
    return [
        sys.executable,
        "-m",
        "mlx_embeddings_lora.train",
        "--model",
        model,
        "--train",
        "--data",
        str(data_dir),
        "--train-type",
        "lora",
        "--train-mode",
        "infonce",
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
        "--adapter-path",
        str(adapter_path),
    ]


def run(command: Sequence[str]) -> int:
    """Run a training command, streaming its output to the terminal.

    :param command: the argument list, for example from :func:`train_command`.
    :return: the exit status.
    """
    return subprocess.run(command, check=False).returncode  # noqa: S603


def write_pairs(pairs: Sequence[Pair], path: Path) -> None:
    """Write pairs as JSON Lines, in the format ``mlx-embeddings-lora`` reads.

    :param pairs: the training pairs.
    :param path: the file to write.
    """
    lines = []
    for pair in pairs:
        record = {"anchor": pair.anchor, "positive": pair.positive}
        if pair.negative:
            record["negative"] = pair.negative
        lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
```

## `src/minirag/mlx_backend.py`

```python
"""Embed text on Apple Silicon with ``mlx-embeddings``: the real embedder (needs ``pip install minirag-book[mlx]``)."""

import importlib
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.vectors import normalize
from minirag.vectors import round32

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.vectors import Vector


class _Outputs(Protocol):
    text_embeds: _Rows


class _Rows(Protocol):
    def tolist(self) -> list[list[float]]: ...


class _Model(Protocol):
    def __call__(self, input_ids: object, *, attention_mask: object) -> _Outputs: ...


class _Tokenizer(Protocol):
    def batch_encode_plus(
        self, texts: Sequence[str], *, return_tensors: str, padding: bool, truncation: bool, max_length: int
    ) -> dict[str, object]: ...


class MlxEmbedder:
    """Embed text with any model that ``mlx-embeddings`` can load (BERT, ModernBERT, Qwen3...).

    The model is downloaded from the Hugging Face Hub on first use. Vectors are normalized to unit length.

    :param model_id: a Hugging Face model id, for example ``mlx-community/all-MiniLM-L6-v2-4bit``.
    :param query_prefix: text put before every query; some models need an instruction here.
    :param document_prefix: text put before every document.
    :param max_length: the most tokens per text; longer texts are cut.
    :param batch_size: how many texts to embed at once.
    :raises ImportError: if ``mlx-embeddings`` is not installed.
    """

    def __init__(
        self,
        model_id: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        utils = importlib.import_module("mlx_embeddings.utils")
        self._model: _Model
        self._tokenizer: _Tokenizer
        self._model, self._tokenizer = utils.load(model_id)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.max_length = max_length
        self.batch_size = batch_size
        self.name = "mlx-" + model_id.replace("/", "_")
        self.dim = len(self._encode(["dimension probe"])[0])

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages; see :class:`~minirag.embedders.Embedder`.

        :param texts: the passages.
        :return: one unit-length vector per text.
        """
        return self._encode([self.document_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed queries; see :class:`~minirag.embedders.Embedder`.

        :param texts: the queries.
        :return: one unit-length vector per text.
        """
        return self._encode([self.query_prefix + t for t in texts])

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self._tokenizer.batch_encode_plus(
                batch, return_tensors="mlx", padding=True, truncation=True, max_length=self.max_length
            )
            outputs = self._model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
            vectors += [round32(normalize(tuple(row))) for row in outputs.text_embeds.tolist()]
        return vectors
```

## `src/minirag/factory.py`

```python
"""Choose an embedder from a short text such as ``hashing:512`` or ``mlx:mlx-community/all-MiniLM-L6-v2-4bit``."""

from typing import TYPE_CHECKING

from minirag.embedders import HashingEmbedder

if TYPE_CHECKING:
    from minirag.embedders import Embedder

DEFAULT_MLX_MODEL = "mlx-community/all-MiniLM-L6-v2-4bit"


def make_embedder(spec: str) -> Embedder:
    """Build an embedder from its specification.

    >>> make_embedder("hashing:128").dim
    128

    :param spec: ``hashing``, ``hashing:<dim>``, ``mlx`` (the default model) or ``mlx:<model id>``.
    :return: the embedder.
    :raises ValueError: if the specification is not understood.
    :raises ImportError: for ``mlx`` if ``mlx-embeddings`` is not installed.
    """
    kind, _, argument = spec.partition(":")
    if kind == "hashing":
        return HashingEmbedder(int(argument) if argument else 256)
    if kind == "mlx":
        from minirag.mlx_backend import MlxEmbedder  # noqa: PLC0415 - imported late: it needs Apple Silicon

        return MlxEmbedder(argument or DEFAULT_MLX_MODEL)
    raise ValueError(f"unknown embedder {spec!r}: use hashing[:dim] or mlx[:model]")
```

## `src/minirag/cli.py`

```python
"""Run the character bible from a terminal: ``python -m minirag --help``."""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from minirag import consistency
from minirag import finetune
from minirag.bible import CharacterBible
from minirag.demo import benchmark as demo_benchmark
from minirag.demo import write_demo
from minirag.factory import make_embedder
from minirag.llm import LlmError
from minirag.llm import OpenAiChat
from minirag.metrics import Benchmark
from minirag.metrics import evaluate

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from minirag.bible import SyncReport


type Command = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run a command.

    :param argv: the arguments; ``None`` (the default) means ``sys.argv[1:]``.
    :return: the exit status.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (LlmError, FileNotFoundError, KeyError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _bible(args: argparse.Namespace, *, llm: bool = False) -> CharacterBible:
    return _synced(args, llm=llm)[0]


def _synced(args: argparse.Namespace, *, llm: bool = False) -> tuple[CharacterBible, SyncReport]:
    state = Path(args.state) if args.state else None
    model = OpenAiChat(args.llm_url, args.llm_model) if llm else None
    bible = CharacterBible(
        Path(args.vault), make_embedder(args.embedder), llm=model, state_dir=state, index_kind=args.index
    )
    report = bible.sync()
    for path, problems in report.problems.items():
        print(f"warning: {path}: {'; '.join(problems)}", file=sys.stderr)
    return bible, report


def _ask(args: argparse.Namespace) -> int:
    answer = _bible(args, llm=True).ask(args.question, args.k)
    print(answer.text)
    for number in answer.cited:
        print(f"  [{number}] {answer.passages[number - 1].title}")
    if answer.invalid:
        print(f"warning: the answer cites sources that do not exist: {list(answer.invalid)}", file=sys.stderr)
    return 0


def _check(args: argparse.Namespace) -> int:
    bible = _bible(args, llm=True)
    assert bible.llm is not None
    issues = consistency.check_all(bible.llm, bible)
    for issue in issues:
        print(f"{' + '.join(issue.characters)}: {issue.description}")
    print(f"{len(issues)} issue(s)")
    return 0


def _demo(args: argparse.Namespace) -> int:
    files = write_demo(Path(args.vault))
    print(f"wrote {len(files)} files to {args.vault}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    bible = _bible(args)
    golden = Benchmark.load(Path(args.benchmark)) if args.benchmark else demo_benchmark()
    for mode in ("keyword", "semantic", "hybrid"):
        report = evaluate(lambda q, k, m=mode: bible.paths(q, k, m), golden)  # type: ignore[misc]
        print(f"{mode:<9} {report.format()}")
    return 0


def _finetune(args: argparse.Namespace) -> int:
    bible = _bible(args)
    golden = Benchmark.load(Path(args.benchmark)) if args.benchmark else demo_benchmark()
    train, test = golden.split(seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    finetune.write_pairs(finetune.make_pairs(train, bible), out / "train.jsonl")
    finetune.write_pairs(finetune.make_pairs(test, bible, hard_negatives=False), out / "valid.jsonl")
    test.save(out / "test-queries.jsonl")
    command = finetune.train_command(args.model, out, out / "adapter")
    print(" ".join(command))
    return finetune.run(command) if args.run else 0


def _map(args: argparse.Namespace) -> int:
    for point in sorted(_bible(args).cast_map(args.groups), key=lambda p: (p.group, p.name)):
        print(f"group {point.group}  ({point.x:+.2f}, {point.y:+.2f})  {point.name}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minirag", description="Search and question a folder of character files.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("vault", help="the folder of Markdown character files")
    common.add_argument("--embedder", default="hashing", help="hashing[:dim] or mlx[:model-id] (default: hashing)")
    common.add_argument("--state", help="a folder to keep the index in between runs")
    common.add_argument("--index", default="hnsw", choices=["hnsw", "flat", "none"])
    common.add_argument(
        "--llm-url", default="http://127.0.0.1:8000/v1", help="an OpenAI-compatible server, e.g. mlx_lm.server"
    )
    common.add_argument("--llm-model", default="default")
    sub.add_parser("demo", help="write a demo cast and golden set into VAULT").add_argument("vault")
    sub.add_parser("sync", parents=[common], help="index the vault and report what changed")
    search = sub.add_parser("search", parents=[common], help="find the best-matching chunks")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--mode", default="hybrid", choices=["semantic", "keyword", "hybrid"])
    similar = sub.add_parser("similar", parents=[common], help="find characters like one character")
    similar.add_argument("path")
    similar.add_argument("-k", type=int, default=5)
    ask = sub.add_parser("ask", parents=[common], help="answer a question with a local LLM, citing sources")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    sub.add_parser("check", parents=[common], help="look for contradictions with a local LLM")
    evaluation = sub.add_parser("eval", parents=[common], help="measure retrieval on a golden set")
    evaluation.add_argument("--benchmark", help="a benchmark .jsonl; the demo set by default")
    cast = sub.add_parser("map", parents=[common], help="group characters and place them on a map")
    cast.add_argument("--groups", type=int, default=3)
    tune = sub.add_parser("finetune", parents=[common], help="prepare data and the command to fine-tune the embedder")
    tune.add_argument("--benchmark")
    tune.add_argument("--out", default="finetune-data")
    tune.add_argument("--model", default="mlx-community/all-MiniLM-L6-v2-4bit")
    tune.add_argument("--seed", type=int, default=0)
    tune.add_argument("--run", action="store_true", help="run the training command instead of only printing it")
    return parser


def _search(args: argparse.Namespace) -> int:
    for hit in _bible(args).search(args.query, args.k, args.mode):
        print(f"{hit.score:.3f}  {hit.name} · {hit.section}: {hit.text}")
    return 0


def _similar(args: argparse.Namespace) -> int:
    for item in _bible(args).similar(args.path, args.k):
        print(f"{item.score:.3f}  {item.name}  ({item.path})")
    return 0


def _sync(args: argparse.Namespace) -> int:
    report = _synced(args)[1]
    print(f"added {len(report.added)}, changed {len(report.changed)}, removed {len(report.removed)}")
    return 0


COMMANDS: dict[str, Command] = {
    "ask": _ask,
    "check": _check,
    "demo": _demo,
    "eval": _eval,
    "finetune": _finetune,
    "map": _map,
    "search": _search,
    "similar": _similar,
    "sync": _sync,
}
```

## `src/minirag/__main__.py`

```python
"""Run ``python -m minirag``."""

import sys

from minirag.cli import main

sys.exit(main())
```

## `src/minirag/__init__.py`

```python
"""Embeddings, vector search and RAG, built one chapter at a time on top of minidb."""

from minirag.bible import CharacterBible
from minirag.bm25 import Bm25Index
from minirag.embedders import Embedder
from minirag.embedders import HashingEmbedder
from minirag.fusion import reciprocal_rank_fusion
from minirag.hnsw import HnswIndex
from minirag.llm import ChatModel
from minirag.llm import OpenAiChat
from minirag.metrics import Benchmark
from minirag.metrics import evaluate
from minirag.nearest import FlatIndex
from minirag.rag import RagPipeline
from minirag.store import VectorDatabase
from minirag.vector_type import VectorType

__all__ = [
    "Benchmark",
    "Bm25Index",
    "CharacterBible",
    "ChatModel",
    "Embedder",
    "FlatIndex",
    "HashingEmbedder",
    "HnswIndex",
    "OpenAiChat",
    "RagPipeline",
    "VectorDatabase",
    "VectorType",
    "evaluate",
    "reciprocal_rank_fusion",
]
```

## `examples/hnsw_benchmark.py`

```python
"""Measure exact search against HNSW: build time, query time and recall for several search widths."""

import random
import time

from minirag.hnsw import HnswIndex
from minirag.nearest import FlatIndex

N, DIM, QUERIES, K = 3000, 64, 100, 10


def main() -> None:
    """Build both indexes on random vectors and print the comparison."""
    rng = random.Random(42)  # noqa: S311
    vectors = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(N)]
    queries = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(QUERIES)]
    flat = FlatIndex("flat", ["v"])
    hnsw = HnswIndex("hnsw", ["v"], m=16, ef_construction=100, seed=1)
    for name, index in (("flat", flat), ("hnsw", hnsw)):
        start = time.perf_counter()
        for rowid, v in enumerate(vectors):
            index.add(rowid, {"v": v})
        print(f"build {name:<5} {N} x {DIM}: {time.perf_counter() - start:6.2f} s")
    start = time.perf_counter()
    truth = [{r for r, _ in flat.search(q, K)} for q in queries]
    flat_ms = (time.perf_counter() - start) / QUERIES * 1000
    print(f"query flat : {flat_ms:7.2f} ms, recall@{K} = 1.000")
    for ef in (10, 20, 50, 200):
        start = time.perf_counter()
        found = [{r for r, _ in hnsw.search(q, K, ef=ef)} for q in queries]
        ms = (time.perf_counter() - start) / QUERIES * 1000
        recall = sum(len(f & t) for f, t in zip(found, truth, strict=True)) / (QUERIES * K)
        print(f"query hnsw : {ms:7.2f} ms, recall@{K} = {recall:.3f}  (ef={ef}, {flat_ms / ms:.1f}x faster)")


if __name__ == "__main__":
    main()
```

## `examples/numpy_vs_python.py`

```python
"""Compare scoring one query against 20 000 vectors in pure Python and in numpy (run with ``uv run --with numpy``)."""

import math
import random
import time

N, DIM = 20_000, 384


def main() -> None:
    """Time both ways of computing 20 000 dot products."""
    rng = random.Random(0)  # noqa: S311
    vectors = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(N)]
    query = tuple(rng.gauss(0, 1) for _ in range(DIM))
    start = time.perf_counter()
    scores = [math.sumprod(query, v) for v in vectors]
    python_ms = (time.perf_counter() - start) * 1000
    print(f"pure Python (math.sumprod): {python_ms:8.1f} ms for {N} x {DIM}")
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        print("numpy is not installed: run `uv run --with numpy python -m examples.numpy_vs_python`")
        return
    matrix = np.array(vectors, dtype=np.float32)
    start = time.perf_counter()
    fast = matrix @ np.array(query, dtype=np.float32)
    numpy_ms = (time.perf_counter() - start) * 1000
    print(f"numpy (matrix @ vector)   : {numpy_ms:8.1f} ms  ({python_ms / numpy_ms:.0f}x faster)")
    print(
        f"largest difference between the two: {max(abs(a - float(b)) for a, b in zip(scores, fast, strict=True)):.4f}"
    )


if __name__ == "__main__":
    main()
```

## `examples/compare_retrieval.py`

```python
"""Measure keyword, semantic and hybrid retrieval on the demo cast, then sweep chunking and context settings."""

import tempfile
from pathlib import Path

from minirag.bible import CharacterBible
from minirag.demo import benchmark
from minirag.demo import write_demo
from minirag.embedders import HashingEmbedder
from minirag.metrics import evaluate
from minirag.tuning import format_table
from minirag.tuning import sweep


def main() -> None:
    """Print the three modes, then a sweep over ``context`` and ``max_words``."""
    golden = benchmark()
    with tempfile.TemporaryDirectory() as folder:
        write_demo(Path(folder))
        bible = CharacterBible(Path(folder), HashingEmbedder())
        bible.sync()
        for mode in ("keyword", "semantic", "hybrid"):
            report = evaluate(lambda q, k, m=mode: bible.paths(q, k, m), golden, ks=(1, 5))  # type: ignore[misc]
            print(f"{mode:<9} {report.format()}")
        print()

        def build(context: bool, max_words: int, mode: str):  # noqa: ANN202, FBT001
            variant = CharacterBible(Path(folder), HashingEmbedder(), context=context, max_words=max_words)
            variant.sync()
            return lambda q, k: variant.paths(q, k, mode)  # type: ignore[arg-type]

        grid = {"context": [True, False], "max_words": [10, 80], "mode": ["semantic", "hybrid"]}
        print(format_table(sweep(grid, build, golden, ks=(5,)), ["ndcg@5", "recall@5", "mrr"]))


if __name__ == "__main__":
    main()
```

## `examples/run_tests.py`

```python
"""Load the test suite and run it, as the continuous-integration job does."""

import sys
import unittest


def main() -> int:
    """Load ``tests`` and run every test.

    :return: 0 if all tests passed, 1 otherwise.
    """
    suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
```

## `tests/test_vectors.py`

```python
"""Test vectors, the Vector column type, text splitting and embedders."""

import math
import unittest

from minidb import Column
from minidb import Database
from minidb import DomainError
from minidb import Storage

from minirag.embedders import HashingEmbedder
from minirag.text import chunk_sections
from minirag.text import chunk_sentences
from minirag.text import chunk_words
from minirag.text import split_sentences
from minirag.text import tokenize
from minirag.vector_type import VectorType
from minirag.vectors import cosine
from minirag.vectors import decode
from minirag.vectors import dot
from minirag.vectors import encode
from minirag.vectors import mean
from minirag.vectors import normalize
from minirag.vectors import pack
from minirag.vectors import round32
from minirag.vectors import unpack


class VectorMathTests(unittest.TestCase):
    def test_cosine_of_parallel_and_orthogonal(self) -> None:
        assert math.isclose(cosine((1.0, 2.0), (2.0, 4.0)), 1.0)
        assert math.isclose(cosine((1.0, 0.0), (0.0, 1.0)), 0.0, abs_tol=1e-12)
        assert cosine((0.0, 0.0), (1.0, 1.0)) == 0.0

    def test_normalize_gives_unit_length_and_rejects_zero(self) -> None:
        assert math.isclose(math.hypot(*normalize((3.0, 4.0))), 1.0)
        with self.assertRaises(ValueError):
            normalize((0.0, 0.0))

    def test_dot_needs_equal_lengths(self) -> None:
        assert dot((1.0, 2.0), (3.0, 4.0)) == 11.0
        with self.assertRaises(ValueError):
            dot((1.0,), (1.0, 2.0))

    def test_pack_unpack_and_encode_decode_round_trip_at_float32(self) -> None:
        v = (0.1, -2.5, 1e-3)
        assert unpack(pack(v)) == round32(v)
        assert decode(encode(v)) == round32(v)
        assert len(pack(v)) == 12

    def test_mean(self) -> None:
        assert mean([(0.0, 2.0), (2.0, 4.0)]) == (1.0, 3.0)
        with self.assertRaises(ValueError):
            mean([])


class VectorTypeTests(unittest.TestCase):
    def test_normalizes_lists_and_checks_dimension(self) -> None:
        column = Column("v", VectorType(3))
        assert column.prepare([1, 2, 3]) == (1.0, 2.0, 3.0)
        with self.assertRaises(DomainError):
            column.prepare([1, 2])

    def test_rejects_text_non_numbers_and_non_finite(self) -> None:
        column = Column("v", VectorType(2))
        for bad in ("ab", b"ab", 5, ["a", "b"], [1.0, math.nan], [math.inf, 1.0]):
            with self.assertRaises(DomainError):
                column.prepare(bad)

    def test_primitive_round_trip_and_bad_stored_values(self) -> None:
        t = VectorType(2)
        v = t.normalize([0.1, 0.2])
        assert t.from_primitive(t.to_primitive(v)) == v
        assert t.from_primitive(None) is None
        assert t.to_primitive(None) is None
        for bad in (5, "***", encode((1.0, 2.0, 3.0))):
            with self.assertRaises(DomainError):
                t.from_primitive(bad)

    def test_dimension_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            VectorType(0)

    def test_vectors_survive_a_restart(self) -> None:
        import shutil
        import tempfile

        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        for step in ("write", "read"):
            db = Database()
            db.create_table("v", [Column("x", VectorType(2))])
            db.attach(Storage(folder, sync=False))
            if step == "write":
                db.insert("v", {"x": (0.25, 0.5)})
                db.checkpoint()
            else:
                assert db.select("v")[0]["x"] == (0.25, 0.5)
            db.close()


class TextTests(unittest.TestCase):
    def test_tokenize_and_sentences(self) -> None:
        assert tokenize("Ada's 2nd act!") == ["ada", "s", "2nd", "act"]
        assert split_sentences("Hi there. How are you? Fine!") == ["Hi there.", "How are you?", "Fine!"]

    def test_chunk_sentences_packs_whole_sentences(self) -> None:
        assert chunk_sentences("One two. Three four. Five.", max_words=4) == ["One two. Three four.", "Five."]
        assert chunk_sentences("a b c d e f g h", max_words=3) == ["a b c d e f g h"]
        with self.assertRaises(ValueError):
            chunk_sentences("x", max_words=0)

    def test_chunk_words_overlaps(self) -> None:
        assert chunk_words("a b c d e f", size=4, overlap=2) == ["a b c d", "c d e f"]
        assert chunk_words("a b", size=4, overlap=1) == ["a b"]
        with self.assertRaises(ValueError):
            chunk_words("a", size=2, overlap=2)

    def test_chunk_sections_follow_headings(self) -> None:
        chunks = chunk_sections("Intro text.\n## Goal\nWin.\n## Fear\nLosing. Always.")
        assert [(c.section, c.text, c.position) for c in chunks] == [
            ("", "Intro text.", 0),
            ("Goal", "Win.", 1),
            ("Fear", "Losing. Always.", 2),
        ]
        assert chunk_sections("") == []


class HashingEmbedderTests(unittest.TestCase):
    def test_vectors_are_unit_length_and_deterministic(self) -> None:
        e = HashingEmbedder(64)
        a, b = e.embed_documents(["the old sailor", "the old sailor"])
        assert a == b
        assert math.isclose(math.hypot(*a), 1.0, rel_tol=1e-6)
        assert e.embed_queries(["x"])[0] == e.embed_documents(["x"])[0]

    def test_shared_words_are_closer_than_unrelated_text(self) -> None:
        e = HashingEmbedder(256)
        q, near, far = e.embed_documents(["old sailor drowned", "the old sailor", "baker bakes bread"])
        assert cosine(q, near) > cosine(q, far)

    def test_empty_text_and_bad_dimension(self) -> None:
        e = HashingEmbedder(16)
        assert e.embed_documents([""])[0][0] == 1.0
        with self.assertRaises(ValueError):
            HashingEmbedder(4)
        assert HashingEmbedder(16, bigrams=False).name == "hashing-16"
```

## `tests/test_search.py`

```python
"""Test the vector indexes, BM25, rank fusion, metrics and benchmarks."""

import random
import tempfile
import unittest
from pathlib import Path

from minidb import Column
from minidb import SchemaError
from minidb import Text

from minirag.bm25 import Bm25Index
from minirag.fusion import reciprocal_rank_fusion
from minirag.hnsw import HnswIndex
from minirag.metrics import Benchmark
from minirag.metrics import Query
from minirag.metrics import average_precision
from minirag.metrics import evaluate
from minirag.metrics import ndcg_at_k
from minirag.metrics import precision_at_k
from minirag.metrics import recall_at_k
from minirag.metrics import reciprocal_rank
from minirag.nearest import FlatIndex
from minirag.store import VectorDatabase
from minirag.vector_type import VectorType


def _random_vectors(n: int, dim: int, seed: int) -> list[tuple[float, ...]]:
    rng = random.Random(seed)  # noqa: S311
    return [tuple(rng.gauss(0, 1) for _ in range(dim)) for _ in range(n)]


class FlatIndexTests(unittest.TestCase):
    def test_finds_the_closest_and_ignores_zero_vectors(self) -> None:
        index = FlatIndex("i", ["v"])
        index.add(1, {"v": (1.0, 0.0)})
        index.add(2, {"v": (0.0, 1.0)})
        index.add(3, {"v": (0.0, 0.0)})
        index.add(4, {"v": None})
        assert len(index) == 2
        assert [r for r, _ in index.search((0.9, 0.1), 2)] == [1, 2]
        assert index.search((0.0, 0.0), 2) == []

    def test_remove_lookup_and_distinct_keys(self) -> None:
        index = FlatIndex("i", ["v"])
        index.add(1, {"v": (1.0, 0.0)})
        index.add(2, {"v": (2.0, 0.0)})
        assert index.lookup(((3.0, 0.0),)) == {1, 2}
        assert index.lookup(((0.0, 0.0),)) == set()
        assert index.distinct_keys() == 1
        index.remove(1, {"v": (1.0, 0.0)})
        index.remove(99, {"v": (1.0, 0.0)})
        assert index.lookup(((1.0, 0.0),)) == {2}

    def test_needs_exactly_one_column(self) -> None:
        with self.assertRaises(ValueError):
            FlatIndex("i", ["a", "b"])


class HnswTests(unittest.TestCase):
    def test_recall_against_exact_search(self) -> None:
        vectors = _random_vectors(600, 24, seed=1)
        flat, hnsw = FlatIndex("f", ["v"]), HnswIndex("h", ["v"], seed=3)
        for rowid, v in enumerate(vectors, start=1):
            flat.add(rowid, {"v": v})
            hnsw.add(rowid, {"v": v})
        queries = _random_vectors(30, 24, seed=2)
        found = sum(len({r for r, _ in flat.search(q, 10)} & {r for r, _ in hnsw.search(q, 10)}) for q in queries)
        assert found / (30 * 10) > 0.95

    def test_same_seed_builds_the_same_graph(self) -> None:
        vectors = _random_vectors(80, 8, seed=5)
        a, b = HnswIndex("a", ["v"], seed=9), HnswIndex("b", ["v"], seed=9)
        for rowid, v in enumerate(vectors):
            a.add(rowid, {"v": v})
            b.add(rowid, {"v": v})
        assert a._links == b._links

    def test_removed_rows_are_never_returned(self) -> None:
        vectors = _random_vectors(120, 8, seed=7)
        index = HnswIndex("h", ["v"], m=4, ef_construction=20)
        for rowid, v in enumerate(vectors):
            index.add(rowid, {"v": v})
        for rowid in range(0, 120, 2):
            index.remove(rowid, {"v": vectors[rowid]})
        for q in _random_vectors(10, 8, seed=8):
            assert all(r % 2 == 1 for r, _ in index.search(q, 10))
        assert len(index) == 60

    def test_empty_and_single(self) -> None:
        index = HnswIndex("h", ["v"])
        assert index.search((1.0, 0.0), 3) == []
        index.add(1, {"v": (1.0, 0.0)})
        assert [r for r, _ in index.search((0.5, 0.5), 3)] == [1]
        index.remove(1, {"v": (1.0, 0.0)})
        assert index.search((1.0, 0.0), 3) == []


class VectorDatabaseTests(unittest.TestCase):
    def _db(self, kind: str | None) -> VectorDatabase:
        db = VectorDatabase()
        db.create_table("d", [Column("t", Text()), Column("v", VectorType(2))])
        if kind:
            db.table("d").create_index("d_v", ["v"], kind=kind)
        for title, v in [("east", (1.0, 0.0)), ("north", (0.0, 1.0)), ("northeast", (1.0, 1.0))]:
            db.insert("d", {"t": title, "v": v})
        return db

    def test_nearest_with_each_kind_of_index_and_without(self) -> None:
        for kind in ("flat", "hnsw", None):
            hits = self._db(kind).nearest("d", "v", (0.9, 0.1), k=2)
            assert [h.row["t"] for h in hits] == ["east", "northeast"], kind

    def test_index_follows_updates_and_deletes(self) -> None:
        db = self._db("flat")
        db.update("d", {"v": (0.0, 1.0)}, {"t": "east"})
        db.delete("d", {"t": "north"})
        titles = [h.row["t"] for h in db.nearest("d", "v", (0.0, 1.0), k=3)]
        assert sorted(titles) == ["east", "northeast"]

    def test_zero_query_and_unknown_column(self) -> None:
        db = self._db(None)
        assert db.nearest("d", "v", (0.0, 0.0)) == []
        with self.assertRaises(SchemaError):
            db.nearest("d", "nope", (1.0, 0.0))


class Bm25Tests(unittest.TestCase):
    def test_ranks_by_rare_words_and_supports_replace_and_remove(self) -> None:
        index = Bm25Index[str]()
        index.add("a", "the captain sails the ship")
        index.add("b", "the baker bakes the bread")
        index.add("c", "the ship the ship the ship")
        assert index.search("captain ship", 3)[0][0] == "a"
        index.add("a", "nothing relevant here")
        assert [k for k, _ in index.search("captain")] == []
        index.remove("c")
        index.remove("zzz")
        assert len(index) == 2
        assert index.search("ship") == []


class FusionTests(unittest.TestCase):
    def test_items_in_both_lists_win(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
        assert [k for k, _ in fused][:2] == ["b", "a"]

    def test_weights(self) -> None:
        fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 3.0])
        assert fused[0][0] == "b"
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])


class MetricTests(unittest.TestCase):
    def test_each_metric_on_a_hand_worked_example(self) -> None:
        ranked, relevant = ["x", "a", "y", "b"], {"a": 1, "b": 1}
        assert recall_at_k(ranked, relevant, 2) == 0.5
        assert precision_at_k(ranked, relevant, 4) == 0.5
        assert reciprocal_rank(ranked, relevant) == 0.5
        assert round(average_precision(ranked, relevant), 4) == 0.5
        assert round(ndcg_at_k(ranked, relevant, 4), 4) == 0.6509

    def test_graded_relevance_and_empty_cases(self) -> None:
        assert ndcg_at_k(["a", "b"], {"a": 2, "b": 1}, 2) == 1.0
        assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 2) < 1.0
        assert recall_at_k(["a"], {}, 1) == 0.0
        assert average_precision(["a"], {}) == 0.0
        assert ndcg_at_k(["a"], {}, 1) == 0.0
        assert reciprocal_rank(["z"], {"a": 1}) == 0.0


class BenchmarkTests(unittest.TestCase):
    def _benchmark(self) -> Benchmark:
        return Benchmark(tuple(Query(f"q{i}", f"text {i}", {f"d{i}": 1}) for i in range(10)))

    def test_save_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "b.jsonl"
            self._benchmark().save(path)
            assert Benchmark.load(path) == self._benchmark()

    def test_load_reports_the_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "b.jsonl"
            path.write_text('{"id": "a", "text": "t", "relevant": {"x": 1}}\n\n{"id": "b"}\n')
            with self.assertRaisesRegex(ValueError, ":3:"):
                Benchmark.load(path)

    def test_split_is_disjoint_and_repeatable(self) -> None:
        train, test = self._benchmark().split(0.3, seed=4)
        assert len(train.queries) == 7
        assert len(test.queries) == 3
        assert not {q.id for q in train.queries} & {q.id for q in test.queries}
        assert self._benchmark().split(0.3, seed=4) == (train, test)

    def test_evaluate_a_perfect_and_a_useless_system(self) -> None:
        benchmark = self._benchmark()
        perfect = evaluate(lambda q, k: [f"d{q.split()[1]}"][:k], benchmark, ks=(1, 3))
        useless = evaluate(lambda _, k: ["none"][:k], benchmark, ks=(1, 3))
        assert perfect.scores["mrr"] == 1.0
        assert perfect.scores["ndcg@3"] == 1.0
        assert useless.scores["recall@3"] == 0.0
        assert "mrr=1.000" in perfect.format()
        with self.assertRaises(ValueError):
            evaluate(lambda _q, _k: [], Benchmark(()))
```

## `tests/test_rag.py`

```python
"""Test the LLM client, the RAG pipeline, its metrics, the vault, the bible, consistency, tuning and the CLI."""

import contextlib
import http.server
import io
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from minirag import consistency
from minirag import finetune
from minirag import vault
from minirag.bible import CharacterBible
from minirag.castmap import cluster
from minirag.castmap import project
from minirag.cli import main
from minirag.demo import benchmark as demo_benchmark
from minirag.demo import write_demo
from minirag.embedders import HashingEmbedder
from minirag.factory import make_embedder
from minirag.llm import LlmError
from minirag.llm import OpenAiChat
from minirag.llm import ScriptedChat
from minirag.rag import NO_ANSWER
from minirag.rag import Passage
from minirag.rag import RagPipeline
from minirag.rag import build_messages
from minirag.rag import extract_json
from minirag.rag import parse_citations
from minirag.ragmetrics import citation_validity
from minirag.ragmetrics import faithfulness
from minirag.ragmetrics import format_scores
from minirag.ragmetrics import score_answer
from minirag.tuning import best
from minirag.tuning import format_table
from minirag.tuning import sweep


class _Handler(http.server.BaseHTTPRequestHandler):
    """Play the part of ``mlx_lm.server``: answer chat requests with the question's length."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] == "broken":
            payload = b'{"unexpected": true}'
        else:
            reply = f"seen {len(body['messages'])} messages; auth={self.headers.get('Authorization')}"
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Stay quiet."""


class _Server:
    def __enter__(self) -> str:
        self.server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()


class LlmTests(unittest.TestCase):
    def test_openai_chat_talks_to_a_real_http_server(self) -> None:
        with _Server() as url:
            reply = OpenAiChat(url, api_key="k").complete([{"role": "user", "content": "hi"}])
            assert reply == "seen 1 messages; auth=Bearer k"
            with self.assertRaises(LlmError):
                OpenAiChat(url, "broken").complete([{"role": "user", "content": "hi"}])

    def test_unreachable_server_and_bad_url(self) -> None:
        with self.assertRaises(LlmError):
            OpenAiChat("http://127.0.0.1:9/v1", timeout=1).complete([])
        with self.assertRaises(ValueError):
            OpenAiChat("file:///etc/passwd")

    def test_scripted_chat(self) -> None:
        chat = ScriptedChat(["a"])
        assert chat.complete([]) == "a"
        with self.assertRaises(LlmError):
            chat.complete([])
        assert ScriptedChat(lambda m: str(len(m))).complete([{"role": "user", "content": "x"}]) == "1"


class _FixedRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages

    def retrieve(self, query: str, k: int) -> list[Passage]:  # noqa: ARG002
        return self.passages[:k]


PASSAGES = [
    Passage("a", "Ada · Goal", "Ada keeps the light."),
    Passage("m", "Marek · Goal", "Marek wants to sell the land."),
]


class RagTests(unittest.TestCase):
    def test_prompt_numbers_the_sources(self) -> None:
        text = build_messages("Who?", PASSAGES)[1]["content"]
        assert "[1] Ada · Goal" in text
        assert "[2] Marek · Goal" in text
        assert text.endswith("Question: Who?")

    def test_citations_are_split_into_valid_and_invalid(self) -> None:
        assert parse_citations("A [2]. B [1][2]. C [9]. D [0].", 3) == ((2, 1), (9, 0))

    def test_pipeline_answers_with_evidence(self) -> None:
        llm = ScriptedChat(["Ada keeps the light [1]. Marek wants the land [2] [7]."])
        answer = RagPipeline(_FixedRetriever(PASSAGES), llm, k=2).answer("Who wants what?")
        assert answer.cited == (1, 2)
        assert answer.invalid == (7,)
        assert [p.id for p in answer.cited_passages] == ["a", "m"]
        assert citation_validity(answer) == 2 / 3

    def test_no_passages_means_no_model_call(self) -> None:
        llm = ScriptedChat([])
        answer = RagPipeline(_FixedRetriever([]), llm).answer("Anything?")
        assert answer.text == NO_ANSWER
        assert llm.calls == []

    def test_extract_json_from_chatty_replies(self) -> None:
        assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```\nDone.') == {"a": [1, 2]}
        for bad in ("no json here", "{broken"):
            with self.assertRaises(LlmError):
                extract_json(bad)


class RagMetricTests(unittest.TestCase):
    def _answer(self) -> object:
        llm = ScriptedChat(["Ada keeps the light [1]."])
        return RagPipeline(_FixedRetriever(PASSAGES), llm).answer("Who keeps the light?")

    def test_faithfulness_is_the_share_of_supported_claims(self) -> None:
        judge = ScriptedChat(['{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'])
        assert faithfulness(judge, self._answer()) == 0.5  # type: ignore[arg-type]

    def test_faithfulness_skips_abstentions_and_odd_replies(self) -> None:
        abstained = RagPipeline(_FixedRetriever([]), ScriptedChat([])).answer("?")
        assert faithfulness(ScriptedChat([]), abstained) is None
        assert faithfulness(ScriptedChat(['{"claims": "no"}']), self._answer()) is None  # type: ignore[arg-type]
        assert faithfulness(ScriptedChat(['{"claims": []}']), self._answer()) is None  # type: ignore[arg-type]

    def test_score_answer_and_summary(self) -> None:
        answer = self._answer()
        embedder = HashingEmbedder()
        judge = ScriptedChat(['{"claims": [{"claim": "a", "supported": true}]}'])
        scores = score_answer(embedder, "Who keeps the light?", answer, judge)  # type: ignore[arg-type]
        assert scores.faithfulness == 1.0
        assert scores.citation_validity == 1.0
        assert scores.relevance > 0
        assert not scores.abstained
        assert "faithfulness=1.00" in format_scores([scores])
        bare = score_answer(embedder, "q", answer)  # type: ignore[arg-type]
        assert bare.faithfulness is None
        assert "faithfulness=n/a" in format_scores([bare])


class VaultTests(unittest.TestCase):
    def test_parse_reads_front_matter_and_sections(self) -> None:
        text = "---\nid: x1\nname: Ada\nrole: pilot\nimages: [a.png, b.png]\nmood: calm\n---\n# Ada\nIntro.\n## Goal\nFly.\n"
        parsed = vault.parse(text, "ada.md")
        c = parsed.character
        assert (c.id, c.name, c.role, c.images, c.extra) == ("x1", "Ada", "pilot", ["a.png", "b.png"], {"mood": "calm"})
        assert c.sections == {"Introduction": "Intro.", "Goal": "Fly."}
        assert parsed.problems == ()

    def test_render_then_parse_gives_the_same_character(self) -> None:
        original = vault.new_character("n.md", "Nell", "hero")
        original.sections["Goal"] = "Win."
        original.images = ["n.png"]
        original.extra = {"mood": "calm"}
        again = vault.parse(vault.render(original), "n.md").character
        assert again == original

    def test_broken_files_still_load_with_problems(self) -> None:
        unclosed = vault.parse("---\nname: Ada\n## Goal\nFly.", "ada.md")
        assert unclosed.problems
        assert unclosed.character.name == "Ada"
        odd = vault.parse("---\nname: Bo\nthis is not a key value\n---\n", "bo.md")
        assert len(odd.problems) == 1
        assert vault.parse("just text", "old-man_river.md").character.name == "Old Man River"
        assert vault.parse("﻿---\nname: Z\n---\n", "z.md").character.name == "Z"

    def test_yaml_style_lists_and_duplicate_headings(self) -> None:
        text = "---\nname: A\nimages:\n  - one.png\n  - two.png\n---\n## Notes\nx\n## Notes\ny\n"
        c = vault.parse(text, "a.md").character
        assert c.images == ["one.png", "two.png"]
        assert c.sections["Notes"] == "x\ny"

    def test_scan_skips_hidden_folders_and_hash_changes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.md").write_text("a")
            (root / ".obsidian").mkdir()
            (root / ".obsidian" / "x.md").write_text("x")
            assert list(vault.scan(root)) == ["a.md"]
        assert vault.content_hash(b"a") != vault.content_hash(b"b")


class BibleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.vault = self.root / "vault"
        write_demo(self.vault)
        self.embedder = HashingEmbedder()

    def _bible(self, **kwargs: object) -> CharacterBible:
        return CharacterBible(self.vault, self.embedder, **kwargs)  # type: ignore[arg-type]

    def test_sync_adds_changes_and_removes(self) -> None:
        bible = self._bible()
        assert len(bible.sync().added) == 8
        assert bible.sync().unchanged
        (self.vault / "tobias-wren.md").write_text("---\nname: Tobias\n---\n## Goal\nFind a boat.\n")
        (self.vault / "old-bram.md").unlink()
        report = bible.sync()
        assert (report.changed, report.removed) == (["tobias-wren.md"], ["old-bram.md"])
        assert bible.search("boat", 1)[0].path == "tobias-wren.md"
        assert all(h.path != "old-bram.md" for h in bible.search("storyteller fisherman", 10))

    def test_hand_edited_broken_file_is_reported_not_rejected(self) -> None:
        (self.vault / "new.md").write_text("---\nname: Broken\nbad line\n---\n## Goal\nSurvive.\n")
        report = self._bible().sync()
        assert "new.md" in report.problems

    def test_search_modes(self) -> None:
        bible = self._bible()
        bible.sync()
        for mode in ("keyword", "hybrid"):
            assert bible.search("bribes", 3, mode)[0].path == "marek-holt.md"  # type: ignore[arg-type]
        assert bible.search("bribes", 3, "semantic")
        assert bible.paths("lighthouse", 3)[0] in {"ada-vale.md", "marek-holt.md"}
        assert bible.search("zzzz", 3, "keyword") == []

    def test_similar_duplicates_and_map(self) -> None:
        bible = self._bible()
        bible.sync()
        assert len(bible.similar("ada-vale.md", 3)) == 3
        assert bible.duplicates(0.99) == []
        assert bible.duplicates(-1.0)
        points = bible.cast_map(3)
        assert len(points) == 8
        assert {p.group for p in points} <= {0, 1, 2}
        with self.assertRaises(KeyError):
            bible.similar("nobody.md")

    def test_index_survives_a_restart_and_picks_up_edits(self) -> None:
        state = self.root / "state"
        first = self._bible(state_dir=state)
        first.sync()
        first.db.checkpoint()
        first.db.close()
        second = self._bible(state_dir=state)
        assert second.sync().unchanged
        assert second.search("bribes", 1)[0].path == "marek-holt.md"
        (self.vault / "ada-vale.md").write_text("---\nname: Ada\n---\n## Goal\nBake bread.\n")
        assert second.sync().changed == ["ada-vale.md"]

    def test_every_index_kind_agrees_on_the_best_match(self) -> None:
        results = set()
        for kind in ("hnsw", "flat", "none"):
            bible = self._bible(index_kind=kind)
            bible.sync()
            results.add(bible.search("brother drowned", 1, "semantic")[0].path)
        assert results == {"ada-vale.md"}

    def test_portrait_is_stored_as_a_blob(self) -> None:
        (self.vault / "ada-vale.md").write_text("---\nname: Ada\nimages: [ada.png]\n---\n## Goal\nLight.\n")
        (self.vault / "ada.png").write_bytes(b"\x89PNG fake")
        bible = self._bible()
        bible.sync()
        row = next(r for r in bible.db.select("characters") if r["path"] == "ada-vale.md")
        assert row["portrait"] == b"\x89PNG fake"

    def test_ask_cites_chunks_and_needs_a_model(self) -> None:
        with self.assertRaises(RuntimeError):
            self._bible().ask("who?")
        bible = self._bible(llm=ScriptedChat(["Marek takes bribes [1]."]))
        bible.sync()
        answer = bible.ask("who takes bribes?", k=3)
        assert answer.cited == (1,)
        assert answer.cited_passages[0].title.startswith("Marek Holt")


class ConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        write_demo(self.root)
        self.bible = CharacterBible(self.root, HashingEmbedder())
        self.bible.sync()

    def test_related_pairs_follow_name_mentions(self) -> None:
        pairs = consistency.related_pairs(self.bible)
        assert ("ada-vale.md", "marek-holt.md") in pairs
        assert ("ines-calloway.md", "marek-holt.md") in pairs
        assert ("father-anselm.md", "noor-farouk.md") not in pairs

    def test_issues_are_parsed_from_the_reply(self) -> None:
        reply = (
            '{"issues": [{"description": "alone vs market", "quotes": ["lives alone", "walks to the village"]}, {}]}'
        )
        issues = consistency.check_character(ScriptedChat([reply]), self.bible.character("ada-vale.md"))
        assert len(issues) == 1
        assert issues[0].characters == ("ada-vale.md",)
        assert issues[0].quotes == ("lives alone", "walks to the village")

    def test_pair_check_and_bad_shapes(self) -> None:
        a, b = self.bible.character("marek-holt.md"), self.bible.character("ines-calloway.md")
        reply = '{"issues": [{"description": "friends vs no friends", "quotes": []}]}'
        assert consistency.check_pair(ScriptedChat([reply]), a, b)[0].characters == (
            "marek-holt.md",
            "ines-calloway.md",
        )
        assert consistency.check_pair(ScriptedChat(['{"issues": "none"}']), a, b) == []

    def test_check_all_runs_every_check(self) -> None:
        llm = ScriptedChat(lambda _: '{"issues": []}')
        assert consistency.check_all(llm, self.bible) == []
        assert len(llm.calls) == 8 + len(consistency.related_pairs(self.bible))


class MapTests(unittest.TestCase):
    def test_project_keeps_distant_points_apart(self) -> None:
        points = project([(1.0, 0.0, 0.0), (0.9, 0.1, 0.0), (0.0, 0.0, 1.0), (0.0, 0.1, 0.9)])
        assert abs(points[0][0] - points[2][0]) > abs(points[0][0] - points[1][0])
        assert project([(1.0, 0.0)]) == [(0.0, 0.0)]

    def test_cluster_separates_two_groups(self) -> None:
        labels = cluster([(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], 2)
        assert labels[0] == labels[1] != labels[2]
        assert labels[2] == labels[3]
        assert cluster([], 2) == []
        assert cluster([(1.0, 0.0)], 5) == [0]
        with self.assertRaises(ValueError):
            cluster([(1.0, 0.0)], 0)


class TuningTests(unittest.TestCase):
    def test_sweep_tries_every_combination(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        write_demo(root)
        bible = CharacterBible(root, HashingEmbedder())
        bible.sync()

        def build(mode: str, k: int) -> object:
            return lambda q, n: bible.paths(q, max(n, k), mode)  # type: ignore[arg-type]

        trials = sweep({"mode": ["keyword", "hybrid"], "k": [5, 10]}, build, demo_benchmark(), ks=(5,))  # type: ignore[arg-type]
        assert len(trials) == 4
        assert best(trials, "ndcg@5") in trials
        assert "mode=keyword, k=5" in format_table(trials, ["ndcg@5", "mrr"])
        with self.assertRaises(ValueError):
            best([], "mrr")


class FinetuneTests(unittest.TestCase):
    def test_pairs_and_command(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        write_demo(root / "v")
        bible = CharacterBible(root / "v", HashingEmbedder())
        bible.sync()
        train, test = demo_benchmark().split(0.3)
        pairs = finetune.make_pairs(train, bible)
        assert pairs
        assert all(p.negative and p.negative != p.positive for p in pairs)
        assert all(p.negative is None for p in finetune.make_pairs(test, bible, hard_negatives=False))
        out = root / "data"
        out.mkdir()
        finetune.write_pairs(pairs, out / "train.jsonl")
        first = json.loads((out / "train.jsonl").read_text().splitlines()[0])
        assert set(first) == {"anchor", "positive", "negative"}
        command = finetune.train_command("some/model", out, out / "adapter", iters=10)
        assert command[command.index("--iters") + 1] == "10"
        assert "mlx_embeddings_lora.train" in command
        assert finetune.run(["python3", "-c", "raise SystemExit(3)"]) == 3


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.vault = str(self.root / "v")
        self.run_cli("demo", self.vault)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(argv)
        return status, out.getvalue(), err.getvalue()

    def test_sync_search_similar_map_eval(self) -> None:
        assert "added 8" in self.run_cli("sync", self.vault)[1]
        assert "Marek Holt" in self.run_cli("search", self.vault, "bribes", "-k", "1")[1]
        assert "Old Bram" in self.run_cli("similar", self.vault, "ada-vale.md", "-k", "7")[1]
        assert "group" in self.run_cli("map", self.vault)[1]
        output = self.run_cli("eval", self.vault)[1]
        assert all(mode in output for mode in ("keyword", "semantic", "hybrid"))

    def test_errors_become_messages(self) -> None:
        status, _, err = self.run_cli("similar", self.vault, "nobody.md")
        assert status == 1
        assert "error" in err
        status, _, err = self.run_cli("ask", self.vault, "who?", "--llm-url", "http://127.0.0.1:9/v1")
        assert status == 1
        assert "cannot reach" in err

    def test_ask_and_check_with_a_local_server(self) -> None:
        with _Server() as url:
            status, out, _ = self.run_cli("ask", self.vault, "who?", "--llm-url", url)
            assert status == 0
            assert "seen 2 messages" in out
            assert self.run_cli("check", self.vault, "--llm-url", url)[0] == 1  # the stub does not answer in JSON

    def test_finetune_prepares_files_without_running(self) -> None:
        out = self.root / "ft"
        status, text, _ = self.run_cli("finetune", self.vault, "--out", str(out))
        assert status == 0
        assert (out / "train.jsonl").exists()
        assert (out / "valid.jsonl").exists()
        assert "mlx_embeddings_lora.train" in text

    def test_embedder_factory(self) -> None:
        assert make_embedder("hashing").dim == 256
        assert make_embedder("hashing:32").dim == 32
        with self.assertRaises(ValueError):
            make_embedder("nope")
```

---

[🏠 Contents](index.md) · [Next: Appendix C — Answers →](appendix-c-answers.md)
