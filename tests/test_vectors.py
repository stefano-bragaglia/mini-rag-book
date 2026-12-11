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
