[🏠 Contents](index.md) · [← Previous: Chapter 7 — What Embeddings Are For](07-using-embeddings.md)

# Chapter 8 — Chunking and Hybrid Search

Two decisions shape retrieval quality more than most model choices: *what you embed* (the chunk) and *how you combine signals* (hybrid search). Both are cheap to change and, thanks to Chapter 5, cheap to measure.

## 8.1 Why chunk

An embedding of a whole 3,000-word character file is an average of everything in it; the sentence that answers a question is a small part of it, and so is drowned. Embedding models also have an input limit (512 tokens for the one in Chapter 2). So we split documents into **chunks**, embed each, and retrieve chunks.

The trade-off:

* *Small chunks* are precise, but lose context ("She blames herself" with no clue who "she" is) and multiply the index.
* *Large chunks* keep context, but dilute the match and fill a language model's prompt with text it does not need.

## 8.2 Strategies

The module `text.py` implements three:

| Strategy | Function | Idea |
|---|---|---|
| Fixed words | `chunk_words(text, size, overlap)` | windows of `size` words, each overlapping the last by `overlap`, so a sentence cut at a boundary appears whole in one of them |
| Sentences | `chunk_sentences(text, max_words)` | pack whole sentences up to a word limit; never split mid-sentence |
| Structure-aware | `chunk_sections(markdown, max_words)` | split on Markdown headings, then pack sentences within each section |

```python
# src/minirag/text.py (chunk_sentences)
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
```

```pycon
>>> from minirag.text import chunk_words, chunk_sentences, chunk_sections
>>> text = "Ada keeps the light. She never leaves the island. Her brother drowned. She blames herself."
>>> chunk_words(text, size=6, overlap=2)
['Ada keeps the light. She never', 'She never leaves the island. Her', 'island. Her brother drowned. She blames', 'She blames herself.']
>>> chunk_sentences(text, max_words=9)
['Ada keeps the light. She never leaves the island.', 'Her brother drowned. She blames herself.']
>>> [(c.section, c.text) for c in chunk_sections("## Goal\nKeep the light.\n\n## Fear\nThe sea. Water at night.")]
[('Goal', 'Keep the light.'), ('Fear', 'The sea. Water at night.')]
```

The character files are *structured* (Goal, Motivation, Conflict, ...), so the project uses the structure-aware strategy by default: a chunk is never smaller than a thought, and it knows its heading.

## 8.3 Contextual chunks

A chunk such as "She blames herself" is ambiguous in isolation. A cheap and effective fix is to prepend a *context line* to the text that is **embedded** (but not necessarily the text that is shown): the character's name and the section heading. The index then embeds "Ada — Motivation: She blames herself". The `context` option of `CharacterBible` does exactly that; Chapter 12 measures what it gains.

## 8.4 BM25: the lexical half

BM25 ([Robertson 2009](references.md#robertson2009)) scores a document against a query by summing, over the query's words, a weight that is high for words that are *rare in the collection* and that appear *often in the document, with diminishing returns* and *normalized by document length*. It needs no model, handles names and rare terms (which embeddings blur) very well, and misses paraphrases entirely. That is the mirror image of an embedding's strengths, which is why combining them works.

```python
# src/minirag/bm25.py (Bm25Index)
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
```

```pycon
>>> from minirag.bm25 import Bm25Index
>>> index = Bm25Index[str]()
>>> index.add("ada", "Ada keeps the lighthouse and never leaves the island")
>>> index.add("marek", "Marek bribes harbour officials and has no friends")
>>> index.add("ines", "Ines paints portraits of drowned sailors")
>>> [(key, round(score, 2)) for key, score in index.search("who bribes officials", k=2)]
[('marek', 2.02)]
```

## 8.5 Fusing two rankings

Semantic search returns cosine similarities; BM25 returns unbounded scores. They cannot be added. **Reciprocal rank fusion (RRF)** ([Cormack 2009](references.md#cormack2009)) sidesteps the problem by ignoring scores and using only ranks: an item's fused score is the sum, over the rankings it appears in, of `1 / (60 + rank)`. The constant 60, the value the paper used, keeps a single first place from dominating.

```python
# src/minirag/fusion.py (reciprocal_rank_fusion)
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

```pycon
>>> from minirag.fusion import reciprocal_rank_fusion
>>> semantic = ["ada", "noor", "marek"]
>>> keyword = ["marek", "ada", "ines"]
>>> [(key, round(score, 4)) for key, score in reciprocal_rank_fusion([semantic, keyword])]
[('ada', 0.0325), ('marek', 0.0323), ('noor', 0.0161), ('ines', 0.0159)]
```

`ada` is second in one and first in the other; `marek` is third and first; `noor` and `ines` each appear in only one list. The fused list favours what *both* rankings like.

## 8.6 What the measurements say

The numbers in §5.5 are the answer for the demo cast. Hybrid search won on recall@5 (0.964 against 0.857 for keyword and 0.821 for semantic). The chunking sweep in the same listing shows that, with structure-aware chunks, **larger chunks (80 words) beat tiny ones (10 words)** by 0.07 to 0.14 recall@5, and that the contextual prefix helped by a hair in the best configuration (0.766 against 0.763 nDCG@5: well inside the noise of 14 queries, so *do not conclude that it helps*; conclude that you have a harness to find out on your own data).

## Questions and exercises

1. Why does BM25 penalize long documents, and what would happen to short notes without that normalization?
2. In RRF, why use rank instead of score? Construct a case where adding raw scores picks the wrong winner.
3. How does overlap in `chunk_words` change the number of chunks and the index size for a 1,000-word text with size 100 and overlap 20?
4. *Extend:* add a weight to `reciprocal_rank_fusion` so that the semantic ranking counts twice as much as the keyword one. Measure the effect on the demo benchmark.
5. *Measure it:* with `HashingEmbedder`, sweep `max_words` over 5, 10, 20, 40, 80, 160 for hybrid search and tabulate nDCG@5. Is there a sweet spot?
6. *Research:* read the abstract of RRF ([Cormack 2009](references.md#cormack2009)). Against which baselines did it win?

Answers: [Appendix C, Chapter 8](appendix-c-answers.md#chapter-8).

---

[🏠 Contents](index.md) · [Next: Chapter 9 — Local Language Models →](09-local-llms.md)
