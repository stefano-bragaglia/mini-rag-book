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
