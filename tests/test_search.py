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


class StopWordTests(unittest.TestCase):
    def test_question_words_do_not_drive_keyword_search(self) -> None:
        index = Bm25Index[int]()
        index.add(1, "Open a clinic for the families who cannot pay.")
        index.add(2, "She owes a dangerous lender far more money than the ship is worth.")
        index.add(3, "Her closest friend, who has a boat.")
        top = [doc for doc, _ in index.search("who has money issues", 3)]
        self.assertEqual(top[0], 2)
        self.assertNotIn(1, top)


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
