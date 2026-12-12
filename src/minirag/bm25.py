"""Rank documents by keyword matching with Okapi BM25, the classic lexical baseline."""

import heapq
import math
from collections import Counter
from typing import TYPE_CHECKING

from minirag.text import tokenize

if TYPE_CHECKING:
    from collections.abc import Hashable


_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "no",
        "not",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def _terms(text: str) -> list[str]:
    """Return the words of ``text`` that can tell documents apart (no "who", "has", "the"...).

    >>> _terms("Who has the debts?")
    ['debts']

    :param text: a document or a query.
    :return: its lower-case words without the stop words; all of them if every word is a stop word.
    """
    words = tokenize(text)
    return [w for w in words if w not in _STOP_WORDS] or words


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
        counts = Counter(_terms(text))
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
        for word in dict.fromkeys(_terms(query)):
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
