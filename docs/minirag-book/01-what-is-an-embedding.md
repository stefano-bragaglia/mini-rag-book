[🏠 Contents](index.md)

# Chapter 1 — What an Embedding Is

An **embedding** is a list of numbers that stands for something: a word, a sentence, a paragraph, an image. The numbers are chosen so that *things that mean similar things get similar lists*. That one property is enough to build search that understands paraphrases, tools that find near-duplicates, maps of a whole cast of characters, and the retrieval half of a RAG system. This chapter introduces the idea, the vocabulary and the project we build on it.

## 1.1 From words to coordinates

Imagine a map on which every sentence has a position. "The old sailor drowned at sea" sits close to "an elderly mariner lost his life in the water", and far from "the bakery opens at six". If you could ask the map "which sentences are near this one?", you would have a search engine that works by meaning rather than by shared words.

An embedding model is a function that draws such a map. It takes a text and returns a **vector**: a fixed-length list of floating-point numbers, typically between 256 and 4096 of them. Each number is meaningless alone; only the *geometry* means something. Texts are close if their vectors point in nearly the same direction.

The idea has a long history. Salton's vector space model ([Salton 1975](references.md#salton1975)) represented documents as vectors of word counts. word2vec ([Mikolov 2013](references.md#mikolov2013)) learned dense vectors for single words, so that words used in similar contexts landed close together. Sentence-BERT ([Reimers 2019](references.md#reimers2019)) did the same for whole sentences with a transformer network, and today's models are trained on enormous collections of text pairs so that a *question* and a passage that *answers* it end up close.

## 1.2 Measuring closeness

Given two vectors, how close are they? The usual answer is **cosine similarity**: the cosine of the angle between them. It is 1 when they point the same way, 0 when they are unrelated (perpendicular) and -1 when they are opposite. It ignores the vectors' lengths, which is what we want: a long passage and a short one about the same thing should still match.

The formula is the dot product divided by the product of the lengths:

> cos(a, b) = (a · b) / (‖a‖ ‖b‖)

If both vectors have length 1, the division disappears and cosine *is* the dot product. Almost every embedding system therefore **normalizes** vectors to unit length once, when storing them, and uses the dot product afterwards. We do the same.

Here is the arithmetic of the book, in pure Python:

```python
# src/minirag/vectors.py (cosine)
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
```

```python
# src/minirag/vectors.py (normalize)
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
```

The complete module, with the packing functions that [Chapter 3](03-vectors-in-minidb.md) uses, is in [Appendix B](appendix-b-complete-code.md#srcminiragvectorspy).

```pycon
>>> from minirag.vectors import cosine, normalize, dot
>>> cosine((1.0, 0.0), (1.0, 1.0))
0.7071067811865475
>>> cosine((1.0, 0.0), (0.0, 1.0))
0.0
>>> cosine((1.0, 2.0), (2.0, 4.0))
0.9999999999999998
>>> unit = normalize((3.0, 4.0))
>>> unit
(0.6, 0.8)
>>> dot(unit, unit)
1.0
```

The last two lines show the normalization trick: a unit vector's dot product with itself is 1.

## 1.3 Two kinds of "similar"

There are two quite different ways for texts to be similar, and the difference drives most of this book.

* **Lexical** similarity: the texts share *words*. "Who takes bribes?" matches "He takes bribes from smugglers". Classic search engines, and BM25 ([Robertson 2009](references.md#robertson2009)), work this way.
* **Semantic** similarity: the texts share *meaning*, with different words. "Who feels guilty about a drowned sibling?" should match "Her younger brother drowned… She blames herself."

Real embedding models capture the second kind. To see the contrast without downloading any model, we use a deliberately simple embedder that only knows words ([Chapter 2](02-making-embeddings.md) explains how it works):

```pycon
>>> from minirag.embedders import HashingEmbedder
>>> e = HashingEmbedder()
>>> a, b, c = e.embed_documents(["the old sailor drowned", "an elderly mariner lost his life", "the old sailor sang"])
>>> round(cosine(a, b), 3)
0.0
>>> round(cosine(a, c), 3)
0.714
```

The second sentence *means* the same as the first, but shares no word with it, so the word-based embedder sees nothing in common (a cosine near 0). The third sentence means something quite different but shares "the old sailor", so it scores high. A real model reverses the order. That gap between *word overlap* and *meaning* is what a learned embedding closes, and measuring it honestly is the subject of [Chapter 5](05-measuring-retrieval.md).

## 1.4 The project: a character bible you can question

We build a small system around a concrete need. A novelist using the Snowflake method keeps a **character bible**: for every character a goal, a motivation, a conflict, an epiphany and notes. As the cast grows, three problems appear:

1. *Finding*: "which character is afraid of the sea?" without remembering who it was.
2. *Consistency*: the notes for one character contradict the notes for another.
3. *Repetition*: two characters have quietly become the same person.

Embeddings help with the first and third; a language model, fed with retrieved passages, helps with the second and with free-form questions. Over the book we build:

| Layer | What | Chapters |
|---|---|---|
| Vectors | A `Vector` column type, exact and approximate nearest-neighbour indexes in **minidb** | 3, 4, 6 |
| Embeddings | A common interface, a dependency-free embedder, and a real one on Apple Silicon with **mlx-embeddings** | 2 |
| Measurement | Retrieval and RAG metrics, golden sets, a tuning harness | 5, 11, 12 |
| Retrieval | Chunking, BM25, hybrid search | 8 |
| Generation | A local LLM client for `mlx_lm.server`, a RAG pipeline with citations | 9, 10 |
| Application | A folder of Markdown files as the source of truth, and a service and command line over it | 13, 14 |

The database underneath is **minidb**, built in the companion book *Build Your Own Relational Database in Python*; this book uses its release 0.2.0 ([§3.8 of that book](https://github.com/stefano-bragaglia/mini-db-book/blob/main/docs/minidb-book/03-types-and-normalization.md) explains what was added for us). You do not need to have read it, but [Chapter 3](03-vectors-in-minidb.md) here recaps what we rely on.

## 1.5 How to read this book

Every listing is the real source file, included by the book's build script, so what you read is what runs. The `pycon` sessions are *recorded* by that script: their output is what the code printed when the book was built. Every performance figure comes from an actual run, on the machine named beside it. Two things could not be run where the book was written (Apple Silicon was not available): the MLX embedder of [Chapter 2](02-making-embeddings.md) and the fine-tuning command of [Chapter 12](12-tuning.md). They are written to the packages' documented interfaces and kept small; [Appendix A](appendix-a-setup.md) tells you how to try them and what to look for.

## Questions and exercises

1. Why is cosine similarity preferred to Euclidean distance for text embeddings? Name one situation where the two disagree.
2. Normalize `(1, 2, 2)`. What is the dot product of the result with itself?
3. In §1.3 the word-based embedder gives a low score to a pair of sentences with the same meaning. Write two new sentences, one that this embedder would score high and one low, such that your judgement of their meaning is the opposite.
4. *Extend:* write `euclidean(a, b)` and show that for unit vectors `euclidean(a, b)**2 == 2 - 2 * cosine(a, b)`.
5. *Research:* read the abstract of Sentence-BERT ([Reimers 2019](references.md#reimers2019)). What problem with plain BERT does it fix for similarity search?

Answers: [Appendix C, Chapter 1](appendix-c-answers.md#chapter-1).

---

[🏠 Contents](index.md) · [Next: Chapter 2 — Making Embeddings →](02-making-embeddings.md)
