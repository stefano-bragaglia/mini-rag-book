[🏠 Contents](index.md) · [← Previous: Chapter 6 — Fast Search: HNSW](06-fast-search-hnsw.md)

# Chapter 7 — What Embeddings Are For

Search is the famous use, but a vector store supports a family of uses. This chapter shows the ones the Character Bible needs, each with the few lines that make it work. All of them run on the demo cast: eight invented characters, written to the Snowflake headings, stored as Markdown files ([Chapter 13](13-the-vault.md)).

```pycon
>>> import tempfile
>>> from pathlib import Path
>>> from minirag.bible import CharacterBible
>>> from minirag.demo import write_demo
>>> from minirag.embedders import HashingEmbedder
>>> folder = Path(tempfile.mkdtemp())
>>> files = write_demo(folder)
>>> bible = CharacterBible(folder, HashingEmbedder())
>>> report = bible.sync()
>>> len(report.added), len(report.problems)
(8, 0)
>>> sorted(p.name for p in files)
['ada-vale.md', 'benchmark.jsonl', 'father-anselm.md', 'ines-calloway.md', 'lysa-brandt.md', 'marek-holt.md', 'noor-farouk.md', 'old-bram.md', 'tobias-wren.md']
```

`sync` read each file, split it into chunks, embedded them and indexed them ([Chapter 14](14-the-character-bible.md) opens that box).

## 7.1 Semantic search

Embed the query, take the nearest chunks, show where they came from:

```pycon
>>> for hit in bible.search("who takes bribes?", k=3, mode="semantic"):
...     print(f"{hit.score:.2f}  {hit.name:8} {hit.section:12} {hit.text[:50]}")
0.26  Marek Holt Motivation   He grew up poor and is determined never to be poor
0.09  Marek Holt Notes        Marek has no friends and trusts no one.
0.09  Lysa Brandt Goal         Write an exposé on corruption at the harbour and m
```

The result of each hit carries the character's name and the section, so an interface can highlight the matching part of the matching character, not just list files.

## 7.2 Similar characters

A character is described by several chunks. Averaging their unit vectors gives one **centroid** per character, a summary of what the character is about. The cosine of two centroids says how alike two characters are:

```pycon
>>> for s in bible.similar("ada-vale.md", k=3):
...     print(f"{s.score:.2f}  {s.name}")
0.30  Old Bram
0.27  Lysa Brandt
0.26  Marek Holt
```

This answers the author's "who else is like Ada?" and powers a *similar characters* button.

## 7.3 Finding near-duplicates

Run the same comparison over every pair, and report those above a threshold:

```pycon
>>> pairs = bible.duplicates(threshold=0.25)
>>> [(a.name, b.name, round(a.score, 2)) for a, b in pairs][:3]
[('Ada Vale', 'Old Bram', 0.3), ('Marek Holt', 'Tobias Wren', 0.27), ('Ada Vale', 'Lysa Brandt', 0.27)]
```

On a real, large cast the threshold is something you *choose by measuring*: look at the pairs near the line and decide. (The stand-in embedder compares words, so the numbers here reflect shared vocabulary rather than shared personality.)

## 7.4 A map of the cast

Reducing 384 dimensions to 2 lets you *draw* the cast. The project uses two small algorithms, both implemented in pure Python in `castmap.py`:

* **Principal component analysis (PCA)**, by power iteration: find the two directions along which the vectors vary most, and project onto them.
* **k-means clustering**: assign every point to the nearest of *k* centres, move each centre to the mean of its points, repeat.

```python
# src/minirag/castmap.py (cluster)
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
```

```pycon
>>> for p in bible.cast_map(groups=3):
...     print(p.group, f"({p.x:+.2f}, {p.y:+.2f})", p.name)
0 (+0.33, -0.20) Ada Vale
0 (+0.16, +0.45) Father Anselm
2 (-0.63, +0.49) Ines Calloway
2 (-0.11, -0.15) Lysa Brandt
1 (-0.14, -0.34) Marek Holt
2 (-0.28, -0.51) Captain Noor Farouk
0 (+0.61, +0.14) Old Bram
1 (+0.05, +0.12) Tobias Wren
```

Two cautions. The picture is a *projection*, so two points can look near and be far in the real space; and the groups depend on the seed and on *k*. Both are hints for a person to look at, not facts.

## 7.5 Other uses, briefly

* **Deduplication of notes and chunks**, as above, applied to chunks to avoid showing a model the same passage twice.
* **Classification by nearest examples**: label a few characters ("hero", "mentor", "foil") and give a new one the label of its nearest neighbour.
* **Recommendation**: "scenes that mention a character like this one".
* **Query expansion and clustering of questions** to learn what an author asks about most.
* **Image embeddings** put pictures in the same space and are left for a future version: a portrait can be matched to a description with a multimodal model, a natural extension for a character bible with images.

## Questions and exercises

1. Why average *unit* vectors to get a centroid, and should the centroid be normalized again before comparing?
2. What does the cast map show if all characters are described in the same template of sentences?
3. k-means depends on its starting centres. How does `cluster` make runs repeatable, and what does it do with an empty cluster?
4. *Extend:* add `bible.outliers(k)` returning the *k* characters least similar to the cast's average. When would an author want it?
5. *Measure it:* build a benchmark for "similar characters" (for each character, which others count as similar, by your own judgement) and evaluate `similar` with the metrics of Chapter 5.

Answers: [Appendix C, Chapter 7](appendix-c-answers.md#chapter-7).

---

[🏠 Contents](index.md) · [Next: Chapter 8 — Chunking and Hybrid Search →](08-chunking-and-hybrid-search.md)
