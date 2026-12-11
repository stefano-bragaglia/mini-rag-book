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
