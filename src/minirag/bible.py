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

type Mode = Literal["auto", "semantic", "keyword", "hybrid"]
SMALL_CAST_CHUNKS = 100
"""Below this many chunks, ``auto`` search uses meaning alone: keyword matches on so little text are mostly noise."""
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

    def paths(self, query: str, k: int = 5, mode: Mode = "auto") -> list[str]:
        """Return the files of the ``k`` best-matching characters, best first.

        This is the function that benchmarks measure.

        :param query: the query.
        :param k: how many characters to return.
        :param mode: how to match.
        :return: file paths, without repeats.
        """
        ordered = dict.fromkeys(hit.path for hit in self.search(query, k * 4, mode))
        return list(ordered)[:k]

    def search(self, query: str, k: int = 5, mode: Mode = "auto") -> list[SearchHit]:
        """Return the ``k`` best-matching chunks.

        :param query: what to look for.
        :param k: how many chunks to return.
        :param mode: ``"semantic"`` (by meaning), ``"keyword"`` (BM25), ``"hybrid"`` (both, fused) or ``"auto"``:
            semantic for a small cast (fewer than ``SMALL_CAST_CHUNKS`` chunks) with a real embedder, hybrid otherwise
            (a large cast, or the word-based hashing embedder, which needs the keyword half).
        :return: the hits, best first.
        """
        if mode == "auto":
            small = len(self.lexical) < SMALL_CAST_CHUNKS
            mode = "semantic" if small and not self.embedder.name.startswith("hashing") else "hybrid"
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
        return [
            Passage(str(h.chunk_id), f"{h.name} · {h.section}", h.text, h.score) for h in self.bible.search(query, k)
        ]
