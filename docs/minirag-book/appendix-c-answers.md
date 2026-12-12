[🏠 Contents](index.md) · [← Previous: Appendix B — The Complete Code](appendix-b-complete-code.md)

# Appendix C — Answers to the Questions and Exercises

Short answers first, then code where the exercise asks for code. Every `pycon` session below was run by the book's build script and is re-checked by `tools/check_book.py`; the `python` blocks that measure time were run once on the build machine and print numbers that vary from machine to machine. Open-ended items (measure it on your machine, with your own model) have a method, not a result.

## Chapter 1

<a id="chapter-1"></a>

**1.** Cosine looks only at direction, Euclidean distance also at length. A short note and a long chapter about the same subject point the same way but have very different norms, so only cosine calls them close:

```pycon
>>> import math
>>> from minirag.vectors import cosine
>>> cosine((1.0, 0.0), (10.0, 0.0)), math.dist((1.0, 0.0), (10.0, 0.0))
(1.0, 9.0)
```

**2.** The length is 3, so the unit vector is (1/3, 2/3, 2/3), and the dot product of any unit vector with itself is 1:

```pycon
>>> from minirag.vectors import normalize, dot
>>> unit = normalize((1.0, 2.0, 2.0))
>>> unit, round(dot(unit, unit), 6)
((0.3333333333333333, 0.6666666666666666, 0.6666666666666666), 1.0)
```

**3.** Word overlap is what this embedder sees. A pair with the same meaning and no shared words scores near 0; a pair with opposite meaning and shared words scores high:

```pycon
>>> from minirag.embedders import HashingEmbedder
>>> e = HashingEmbedder()
>>> a, b = e.embed_documents(["the old sailor drowned at sea", "the old sailor sang at sea"])
>>> round(cosine(a, b), 2)
0.73
>>> a, b = e.embed_documents(["the sailor drowned", "a mariner perished"])
>>> round(cosine(a, b), 2)
0.0
```

The first pair means very different things and scores high; the second means the same thing and scores 0.

**4.**

```pycon
>>> def euclidean(a, b):
...     return math.dist(a, b)
>>> p, q = normalize((1.0, 2.0, 2.0)), normalize((3.0, 0.0, 4.0))
>>> round(euclidean(p, q) ** 2, 9) == round(2 - 2 * cosine(p, q), 9)
True
```

For unit vectors the two measures rank identically: smaller distance is larger cosine. That is why systems may use either once vectors are normalized.

**5.** Plain BERT compares two sentences by reading them *together* in one pass (a cross-encoder), so ranking *n* sentences against a query, or finding the closest pair among *n*, takes a pass per pair. Sentence-BERT trains the network so that each sentence gets its own vector, computed once and compared with a cheap cosine. That makes semantic search over a large collection practical.

## Chapter 2

<a id="chapter-2"></a>

**1.** Each model draws its own map; the same sentence has unrelated coordinates in two models. With the same dimension nothing raises an error and the scores are simply meaningless. The `VectorType(dim)` guard catches a dimension mismatch only, which is why the bible keeps its state under a folder named after the embedder.

**2.** The zero vector has no direction, so cosine divides by zero and `normalize` cannot scale it. A fixed unit vector keeps the "every vector has unit length" contract, so empty texts do not poison an index with NaN.

**3.** Without a sign, two unrelated words that fall in the same bucket always add to each other, making unrelated texts look more similar. With a random sign per word, a collision adds +1 to one text's bucket and -1 or +1 at random to the other's, so the *expected* effect on the dot product is zero.

**4.** A subclass that also hashes the 3-character sequences of each word. A misspelled query still shares most of its trigrams with the correct word:

```pycon
>>> from itertools import pairwise
>>> from minirag.text import tokenize
>>> from minirag.vectors import round32
>>> class NGramEmbedder(HashingEmbedder):
...     def _embed(self, text):
...         features = []
...         for word in tokenize(text):
...             padded = f"#{word}#"
...             features += [word] + [padded[i : i + 3] for i in range(len(padded) - 2)]
...         values = [0.0] * self.dim
...         for feature in features:
...             bucket, sign = self._bucket(feature)
...             values[bucket] += sign
...         if not any(values):
...             values[0] = 1.0
...         return round32(normalize(values))
>>> plain, grams = HashingEmbedder(256, bigrams=False), NGramEmbedder(256, bigrams=False)
>>> for embedder in (plain, grams):
...     doc, query = embedder.embed_documents(["Marek bribes the officials"])[0], embedder.embed_queries(["briibes"])[0]
...     print(round(cosine(doc, query), 2))
0.0
0.44
```

**5.** The work grows roughly in proportion to the total number of words (on the build machine: 0.03 s, 0.09 s and 0.69 s for 5, 50 and 500 words):

```python
import time
from minirag.embedders import HashingEmbedder

e = HashingEmbedder()
for words in (5, 50, 500):
    texts = [" ".join(f"word{i}" for i in range(words))] * 1000
    start = time.perf_counter()
    e.embed_documents(texts)
    print(words, f"{time.perf_counter() - start:.3f} s")
```

## Chapter 3

<a id="chapter-3"></a>

**1.** The error from rounding to 32 bits is about one part in ten million, far below the differences that decide a ranking. float16 halves the size again but its error (about one part in a thousand) can swap two near-tied results; 8-bit integers quarter the size and need a stored scale, and can lose more. What you gain is memory and speed, and what you lose is a little accuracy, which is measured with the metrics of Chapter 5, not guessed.

**2.** `coerce` turns *input* into the canonical tuple, and rejects what cannot be a vector (`"abc"`, non-numbers). `validate` checks a *canonical* value against the type's rules: the length, and NaN/infinity. minidb splits them because values also arrive from storage, already canonical, where only validation is needed (`from_primitive` calls it).

**3.** For a dense random 384-vector the Base64 form is 2,048 characters and the JSON form several times that:

```pycon
>>> import json, random
>>> from minirag.vectors import encode
>>> rng = random.Random(0)
>>> v = normalize([rng.gauss(0, 1) for _ in range(384)])
>>> json_size, base64_size = len(json.dumps(list(v))), len(encode(v))
>>> base64_size, json_size > 3 * base64_size
(2048, True)
```

**4.**

```pycon
>>> import sys
>>> def tuple_bytes(n, d):
...     one = tuple(float(i) for i in range(d))
...     return n * (sys.getsizeof(one) + d * sys.getsizeof(1.0))
>>> per_vector = tuple_bytes(1, 384)
>>> per_vector, per_vector // (384 * 4)
(12336, 8)
```

A tuple of floats costs about eight times the packed size, so a million 384-dimensional vectors would take about 12 GB as Python objects against 1.5 GB packed: the reason serious stores keep vectors in compact arrays.

**5.** Your own words. The point: the loss pulls a query towards its true passage and away from others, so the geometry of the space ends up encoding *which texts answer which questions*, which is what similarity search uses.

## Chapter 4

<a id="chapter-4"></a>

**1.** With unit vectors the dot product *is* the cosine, so the index can use the cheaper operation. A zero vector has no direction: normalizing it divides by zero, and any ranking against it would be arbitrary, so the result is empty.

**2.** The flat index already stores its vectors in a dict keyed by rowid, so `remove` is *O(1)*. With a plain list it would have to find the entry (*O(n)*) or leave a hole. HNSW removal costs more because every neighbour that linked to the removed node must be repaired.

**3.** A caller could change a returned row and, without validation, indexes or log, change what the database holds. Copies make the database the only place that writes.

**4.** A threshold on the score, applied on top of `nearest`:

```pycon
>>> from minidb import Column, Text
>>> from minirag.store import VectorDatabase
>>> from minirag.vector_type import VectorType
>>> def nearest_above(db, table, column, query, min_score, k=5):
...     return [h for h in db.nearest(table, column, query, k) if h.score >= min_score]
>>> db = VectorDatabase()
>>> _ = db.create_table("t", [Column("n", Text()), Column("v", VectorType(2))])
>>> _ = db.insert("t", {"n": "east", "v": (1.0, 0.0)})
>>> _ = db.insert("t", {"n": "north", "v": (0.0, 1.0)})
>>> [h.row["n"] for h in nearest_above(db, "t", "v", (1.0, 0.1), 0.5)]
['east']
```

A threshold beats a fixed *k* when the number of good answers varies: a RAG prompt should not receive five passages when only one is relevant.

**5.** Run the script below. Expect the flat index to be faster than the scan only by a constant factor (it stores the vectors already normalized, so each query skips the per-row normalization the scan does); both are *O(n·d)* and both grow linearly with the number of rows.

```python
import random
import time
from minidb import Column, Text
from minirag.store import VectorDatabase
from minirag.vector_type import VectorType
from minirag.vectors import normalize

rng = random.Random(0)
for n in (1000, 5000, 20000):
    points = [normalize([rng.gauss(0, 1) for _ in range(64)]) for _ in range(n)]
    for kind in (None, "flat"):
        db = VectorDatabase()
        db.create_table("t", [Column("n", Text()), Column("v", VectorType(64))])
        if kind:
            db.table("t").create_index("t_v", ["v"], kind=kind)
        for i, p in enumerate(points):
            db.insert("t", {"n": str(i), "v": p})
        start = time.perf_counter()
        for q in points[:20]:
            db.nearest("t", "v", q, k=5)
        print(n, kind or "scan", f"{(time.perf_counter() - start) / 20 * 1000:.1f} ms/query")
```

## Chapter 5

<a id="chapter-5"></a>

**1.** With the one relevant item at rank 4 of 10: recall@3 = 0, recall@5 = 1, precision@5 = 0.2, MRR = 0.25, nDCG@5 = 1/log2(5) ≈ 0.431.

```pycon
>>> from minirag.metrics import recall_at_k, precision_at_k, reciprocal_rank, ndcg_at_k
>>> ranked = ["a", "b", "c", "hit", "e", "f", "g", "h", "i", "j"]
>>> relevant = {"hit": 1}
>>> recall_at_k(ranked, relevant, 3), recall_at_k(ranked, relevant, 5), precision_at_k(ranked, relevant, 5)
(0.0, 1.0, 0.2)
>>> reciprocal_rank(ranked, relevant), round(ndcg_at_k(ranked, relevant, 5), 3)
(0.25, 0.431)
```

**2.** Precision@5 divides by 5, but only one item can be right, so the best possible value is 0.2. It measures the share of the list that is useful, which is a different thing from whether the system worked; read each metric against its own ceiling.

**3.** MRR suits "I want the answer" queries (*Who is Ada's brother?*) where one good result at the top is enough. Recall@k suits a RAG feed, where all the passages that matter must be among the *k* shown to the model.

**4.**

```pycon
>>> from minirag.metrics import recall_at_k
>>> def hit_rate_at_k(ranked, relevant, k):
...     return 1.0 if any(relevant.get(item, 0) > 0 for item in ranked[:k]) else 0.0
>>> hit_rate_at_k(ranked, relevant, 3), hit_rate_at_k(ranked, relevant, 5)
(0.0, 1.0)
>>> all(hit_rate_at_k(ranked, relevant, k) == recall_at_k(ranked, relevant, k) for k in range(1, 11))
True
```

With a single relevant item the two are identical.

**5.** Method: write the five queries and their relevant characters from the character files only, add them with `Benchmark(old.queries + new_queries)`, and re-run `examples/compare_retrieval.py`. Expect the ordering of the modes to hold if it was a real effect, and to wobble if it was noise.

**6.** "Zero-shot" means the models are tested on datasets they were *not* trained on. Your cast is, to every model, out of domain, so zero-shot results on a spread of domains are a better guide to a model's behaviour on it than a leaderboard on a single task, and the finding that BM25 stays a strong baseline there argues for keeping it in the mix.

## Chapter 6

<a id="chapter-6"></a>

**1.** With probabilities that halve (roughly) at each layer, each layer has far fewer nodes than the one below it, so a top-down search covers long distances on sparse layers and refines on dense ones, taking about the same number of hops per layer and so a number of hops that grows with the *logarithm* of the collection. Uniform layers would not thin out.

**2.** Nothing breaks: `search` uses `max(ef or self.ef_search, k)`, so the beam is never narrower than the number of results asked for.

**3.** Levels are drawn at random, so without a seed two builds of the same data are different graphs with different recall, and a benchmark could not be repeated. Same data and seed give the same answers:

```pycon
>>> import random
>>> from minirag.hnsw import HnswIndex
>>> rng = random.Random(3)
>>> vectors = [tuple(rng.gauss(0, 1) for _ in range(8)) for _ in range(300)]
>>> def build():
...     index = HnswIndex("h", ["v"], seed=7)
...     for rowid, vector in enumerate(vectors):
...         index.add(rowid, {"v": vector})
...     return index
>>> build().search(vectors[0], 5) == build().search(vectors[0], 5)
True
```

**4.** The query-time width is already an argument of `HnswIndex.search`. Passing it through the database means a method that finds the index and forwards `ef`:

```pycon
>>> from minidb import Column, Text
>>> from minirag.nearest import is_nearest
>>> from minirag.store import VectorDatabase
>>> from minirag.vector_type import VectorType
>>> class TunableDatabase(VectorDatabase):
...     def nearest_ef(self, table, column, query, k=5, ef=None):
...         index = next(i for i in self.table(table).indexes.values() if i.columns == (column,) and is_nearest(i))
...         ranked = index.search(query, k, ef) if isinstance(index, HnswIndex) else index.search(query, k)
...         return [self.table(table).rows[rowid]["n"] for rowid, _ in ranked]
>>> db = TunableDatabase()
>>> _ = db.create_table("t", [Column("n", Text()), Column("v", VectorType(8))])
>>> _ = db.table("t").create_index("t_v", ["v"], kind="hnsw")
>>> for i, v in enumerate(vectors):
...     _ = db.insert("t", {"n": str(i), "v": v})
>>> db.nearest_ef("t", "v", vectors[5], k=1, ef=10)
['5']
```

**5.** Change `N` in `examples/hnsw_benchmark.py` to 10,000 and run it. On the machine used for this book HNSW at `ef=50` only matched exact search at 3,000 vectors; the crossover moves left as *n* grows, because exact search grows linearly and HNSW does not. Report your machine, the Python build and the recall you accepted.

**6.** The abstract credits the layered structure (scale separation) with logarithmic scaling, and the neighbour-selection *heuristic* with the large gain at high recall and **on highly clustered data**. A character cast is clustered (a harbour plot, a village), so the heuristic matters there.

## Chapter 7

<a id="chapter-7"></a>

**1.** Averaging unit vectors weighs every chunk equally regardless of its length. The mean of unit vectors is shorter than 1 when the chunks disagree, so the centroid is normalized again to be a unit vector comparable with others; the project's `_character_vectors` does that.

**2.** If every file follows the same template of sentences, the shared words dominate and the vectors cluster tightly; PCA then stretches tiny differences to fill the picture. The map shows *relative* differences only, and says nothing about how large they are: never read an absolute meaning into it.

**3.** The starting centres are drawn by `random.Random(seed).sample`, so the same seed gives the same clusters. An empty cluster keeps its old centre (`_update` returns `old` when there are no members).

**4.**

```pycon
>>> import tempfile
>>> from pathlib import Path
>>> from minirag.bible import CharacterBible
>>> from minirag.demo import write_demo
>>> bible = CharacterBible(Path(tempfile.mkdtemp()), HashingEmbedder())
>>> _ = write_demo(bible.folder)
>>> _ = bible.sync()
>>> def outliers(bible, k):
...     paths = [row["path"] for row in bible.db.select("characters")]
...     def mean_similarity(path):
...         scores = [s.score for s in bible.similar(path, k=len(paths))]
...         return sum(scores) / len(scores)
...     return sorted(paths, key=mean_similarity)[:k]
>>> outliers(bible, 2)
['ines-calloway.md', 'noor-farouk.md']
```

An author wants it to spot a character who has drifted away from the story's world, or whose file is thin.

**5.** Method: a "similar characters" benchmark has one query per character (its file name as the text) and the characters *you* judge alike as relevant. It evaluates with the same function as retrieval:

```pycon
>>> from minirag.metrics import Benchmark, Query, evaluate
>>> golden = Benchmark((
...     Query("ada", "ada-vale.md", {"old-bram.md": 2}),
...     Query("marek", "marek-holt.md", {"lysa-brandt.md": 1, "noor-farouk.md": 1}),
... ))
>>> report = evaluate(lambda q, k: [s.path for s in bible.similar(q, k)], golden, ks=(3,))
>>> sorted(report.scores)
['map', 'mrr', 'ndcg@3', 'precision@3', 'recall@3']
```

## Chapter 8

<a id="chapter-8"></a>

**1.** Long documents contain more words, so a query word is more likely to appear in them by chance; without length normalization long documents win unfairly. Short notes would lose to chapter-sized texts even when they answer the question.

**2.** BM25 scores can reach tens and cosine scores stay below 1, so adding them lets BM25 decide everything. Ranks are comparable:

```pycon
>>> bm25 = {"x": 12.0, "y": 11.0}
>>> cos = {"y": 0.9, "x": 0.1}
>>> max(bm25, key=lambda d: bm25[d] + cos[d])
'x'
>>> from minirag.fusion import reciprocal_rank_fusion
>>> reciprocal_rank_fusion([["y", "x"], ["y", "x"], ["x", "y"]])[0][0]
'y'
```

The summed raw scores pick `x` although semantic search strongly prefers `y` (0.9 against 0.1); the rank-based fusion treats the two systems as equal voters.

**3.** The window moves by 80 words instead of 100, so there are about 25% more chunks and about 25% more vectors to store and search:

```pycon
>>> from minirag.text import chunk_words
>>> text = " ".join(f"w{i}" for i in range(1000))
>>> len(chunk_words(text, size=100, overlap=0)), len(chunk_words(text, size=100, overlap=20))
(10, 13)
```

**4.** The function already takes weights:

```pycon
>>> semantic = ["a", "b", "c"]
>>> equal, tilted = ([["a", "b"], ["b", "a"]], [1.0, 2.0])
>>> reciprocal_rank_fusion(equal)[0][0], reciprocal_rank_fusion(equal, weights=tilted)[0][0]
('a', 'b')
>>> [k for k, _ in reciprocal_rank_fusion([semantic, ["c", "d"]], weights=[1.0, 2.0])]
['c', 'd', 'a', 'b']
```

To measure the effect on the benchmark, give `CharacterBible.search` the weights (the single place where it calls the fusion) and re-run `compare_retrieval`.

**5.**

```pycon
>>> from minirag.demo import benchmark
>>> demo = Path(tempfile.mkdtemp())
>>> _ = write_demo(demo)
>>> for words in (5, 10, 20, 40, 80, 160):
...     variant = CharacterBible(demo, HashingEmbedder(), max_words=words)
...     _ = variant.sync()
...     report = evaluate(lambda q, k, v=variant: v.paths(q, k, "hybrid"), benchmark(), ks=(5,))
...     print(f"{words:>4}  ndcg@5={report.scores['ndcg@5']:.3f}")
   5  ndcg@5=0.799
  10  ndcg@5=0.799
  20  ndcg@5=0.801
  40  ndcg@5=0.801
  80  ndcg@5=0.801
 160  ndcg@5=0.801
```

On this small benchmark the curve is flat above about 20 words; the character files' sections are short, so larger limits change nothing. The sweet spot is a matter of your own texts.

**6.** RRF beat Condorcet fusion and the individual learning-to-rank methods it was compared with in the paper's experiments, and it needs no training.

## Chapter 9

<a id="chapter-9"></a>

**1.** A local model can be slow, still loading, or not running. Without a timeout the application hangs forever; with one it raises `LlmError`, and the interface should say what happened ("the model did not answer in 300 s") and offer a retry, while search keeps working.

**2.** A fake model makes the *rest of the system* testable with exact, repeatable replies: the RAG pipeline, the citation parser, the judge and the evaluation harness all run in the test suite with no model, no GPU and no randomness. It also documents the protocol by example.

**3.** A new protocol (for instance `StreamingChatModel` with a `stream(...)` method that yields text) rather than a change to `ChatModel`, so existing implementations stay valid; `OpenAiChat` would send `"stream": true` and parse the server-sent events.

**4.** The Keychain is read with the `security` command; the existing client does the rest. It needs macOS to run, so only the structure was checked here:

```python
import subprocess

from minirag.llm import OpenAiChat


def keychain_secret(service: str) -> str:
    """Read a generic password from the macOS Keychain."""
    result = subprocess.run(
        ["security", "find-generic-password", "-s", service, "-w"], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def hosted_chat(base_url: str, model: str, service: str) -> OpenAiChat:
    """Make a client for a hosted, OpenAI-compatible API."""
    return OpenAiChat(base_url, model, api_key=keychain_secret(service))
```

**5.** Your own. The model page lists the licence and the context length; a prompt of 5 chunks of 80 words is under 1,000 tokens, far below any current model's limit.

## Chapter 10

<a id="chapter-10"></a>

**1.** The system prompt tells the model what to do when the sources are silent. The shortcut covers the case in which the model would never see any sources: with nothing to rest on, it would answer from memory, which is exactly what RAG is meant to prevent.

**2.** `Answer.invalid` holds `(3,)`. An interface should not render a link for it and should flag the answer ("cites a source that does not exist"); a stricter application can drop the answer or retry.

**3.** Numbers map unambiguously to the passages shown, even when two passages share a character, and a small model can reproduce `[2]` reliably where it would garble a file name.

**4.** A wrapper retriever that keeps the best-ranked passages within a word budget:

```pycon
>>> from minirag.rag import Passage, RagPipeline
>>> from minirag.llm import ScriptedChat
>>> class Budgeted:
...     def __init__(self, inner, max_words):
...         self.inner, self.max_words = inner, max_words
...     def retrieve(self, query, k):
...         kept, used = [], 0
...         for passage in self.inner.retrieve(query, k):
...             used += len(passage.text.split())
...             if used > self.max_words:
...                 break
...             kept.append(passage)
...         return kept
>>> class Three:
...     def retrieve(self, query, k):
...         return [Passage(str(i), f"P{i}", "word " * 40) for i in range(3)]
>>> len(Budgeted(Three(), 100).retrieve("q", 3)), len(Budgeted(Three(), 500).retrieve("q", 3))
(2, 3)
>>> RagPipeline(Budgeted(Three(), 100), ScriptedChat(["ok [1][2]"])).answer("q").cited
(1, 2)
```

**5.** Method: ten questions at `k=2` and `k=8`, scored with the metrics of Chapter 11. Passages in the middle of a long prompt are used less reliably than those at its ends, so a larger `k` can lower faithfulness even as recall rises.

**6.** In the paper, the retriever (a dense vector index over Wikipedia) and the generator are *learned* components trained for the task. Here both are frozen and used as they come: the retriever is hybrid search and the "training" is the prompt.

## Chapter 11

<a id="chapter-11"></a>

**1.** The *abstention* indicator notices (the answer is the "I don't know" sentence); retrieval metrics notice if retrieval missed. Faithfulness and citation validity do not: an abstention makes no claims and cites nothing, so both are `None`.

**2.** A model tends to favour its own style and reasoning, and to approve its own mistakes ([Zheng 2023](references.md#zheng2023) reports such self-preference); a different judge breaks that correlation.

**3.** `None`. Returning 1.0 would reward an empty answer with a perfect score, and averaging would hide how often the model said nothing. `format_scores` leaves `None` out of the mean and counts abstentions separately.

**4.**

```pycon
>>> from minirag.rag import NO_ANSWER, Answer
>>> def abstention_rate(answers):
...     return sum(a.text.strip() == NO_ANSWER for a in answers) / len(answers) if answers else 0.0
>>> abstained = Answer(NO_ANSWER, (), (), ())
>>> answered = Answer("Ada keeps the lighthouse [1].", (Passage("a", "Ada", "x"),), (1,), ())
>>> abstention_rate([answered, abstained]), abstention_rate([])
(0.5, 0.0)
```

For the two-question test, the answerable question should *not* abstain and the unanswerable one *should*; report both rates.

**5.** Method: for each question run `bible.ask`, then `score_answer(embedder, question, answer, judge)`, and print `format_scores(scores)` for each `k`. Answerable questions want high faithfulness and few abstentions; unanswerable ones want abstention.

**6.** The paper's headline is reference-free evaluation: faithfulness, answer relevance and context relevance can all be computed from the question, the retrieved passages and the answer, with no human-written ground truth. That makes continuous monitoring possible on questions nobody has labelled.

## Chapter 12

<a id="chapter-12"></a>

**1.** Training on the test queries makes a model memorize them; measuring on them afterwards then shows only memory, not generalization. `Benchmark.split` exists to keep the two apart.

**2.** A *hard negative* is a passage that looks right and is wrong (another character with the same fear). Easy negatives (random passages) are already far from the anchor, so the loss on them is near zero from the start and teaches almost nothing.

**3.** LoRA freezes the original weights and trains two small low-rank matrices per adapted layer, whose product is *added* to the frozen weight. There are thousands of times fewer trainable parameters, so training fits in laptop memory; the adapter file contains only those small matrices and is switched on or off without touching the model.

**4.** The cut-offs are the *k* of retrieval; measure several at once:

```pycon
>>> from minirag.demo import benchmark
>>> folder = Path(tempfile.mkdtemp())
>>> _ = write_demo(folder)
>>> bible = CharacterBible(folder, HashingEmbedder())
>>> _ = bible.sync()
>>> report = evaluate(lambda q, k: bible.paths(q, k, "hybrid"), benchmark(), ks=(3, 5, 8))
>>> print(report.format())
mrr=0.794  map=0.770  recall@3=0.750  precision@3=0.333  ndcg@3=0.742  recall@5=0.893  precision@5=0.229  ndcg@5=0.801  recall@8=1.000  precision@8=0.161  ndcg@8=0.836
```

Recall reaches 1.0 at eight passages, at the price of a prompt twice as long as with four.

**5.** Five seeds, same hybrid system, test part only:

```pycon
>>> scores = []
>>> for seed in range(5):
...     _, test = benchmark().split(test_share=0.3, seed=seed)
...     scores.append(evaluate(lambda q, k: bible.paths(q, k, "hybrid"), test, ks=(5,)).scores["recall@5"])
>>> [round(s, 2) for s in scores], round(min(scores), 2), round(max(scores), 2)
([0.88, 1.0, 0.88, 0.75, 0.88], 0.75, 1.0)
```

Four test queries per split make a very coarse instrument: one query is a quarter of the score. This is what "14 queries cannot support a decimal" means in numbers; for fine-tuning you want hundreds of queries.

**6.** The abstract says LoRA reduces the trainable parameters of GPT-3 175B by a factor of 10,000 (and the GPU memory requirement by 3).

## Chapter 13

<a id="chapter-13"></a>

**1.** In 0.1.0 the index is keyed by *path* and the `id` is not looked at, so two files with the same `id` are indexed as two independent characters, which is harmless today. When the app follows renames by `id` (0.2.0), a duplicate must be detected (a copied file) and the copy given a fresh `id`.

**2.** Because other tools write their own keys: Obsidian adds `tags` and `aliases`, scripts add `created`. If the app dropped them on save it would silently destroy data it does not understand.

**3.** A modification time changes when a file is copied, restored from a backup or checked out by Git, and a tool can change a file without changing it; a hash of the bytes changes exactly when the content does.

**4.** The reader already accepts a list written as `- item` lines:

```pycon
>>> from minirag.vault import parse
>>> parsed = parse("---\nname: Ada\nimages:\n  - a.png\n  - b.png\n---\n## Goal\nFly.\n", "ada.md")
>>> parsed.character.images, parsed.problems
(['a.png', 'b.png'], ())
```

**5.**

```python
import tempfile
import time
from pathlib import Path

from minirag.vault import content_hash, new_character, render, scan

folder = Path(tempfile.mkdtemp())
for i in range(1000):
    character = new_character(f"c{i:04d}.md", f"Character {i}")
    character.sections["Goal"] = f"Goal number {i}. " * 20
    (folder / character.path).write_text(render(character), encoding="utf-8")
start = time.perf_counter()
digests = {path: content_hash(file.read_bytes()) for path, file in scan(folder).items()}
print(f"{len(digests)} files in {time.perf_counter() - start:.3f} s")
```

Hashing a thousand small files takes a fraction of a second here. Switch to checking the modification time first when the vault holds many *large* files or lives on a slow network disk, and hash only the files whose time changed.

## Chapter 14

<a id="chapter-14"></a>

**1.** The vector table has a fixed dimension, so a second embedder with the same dimension would load the first one's vectors without any error and the searches would return nonsense. The sub-folder named after the embedder (which includes its dimension) prevents it.

**2.** Rebuilding is a single pass over the stored chunk text, a few milliseconds per thousand chunks, and persisting it would need its own format and a way to invalidate it when chunks change. It would stop being cheap at the scale of millions of chunks, where opening the vault would take noticeable time.

**3.** The file's hash differs from the stored one, so `_index_file` runs: `_forget` removes the old lexical entries and deletes the character's row (the foreign key cascades to its chunks), the file is parsed again, a new `characters` row is inserted, the chunks are embedded and inserted (updating the vector index), and the cached centroids are cleared. Other characters' rows are untouched.

**4.** A where-clause on the table, not a Python loop over the rows:

```pycon
>>> bible = CharacterBible(folder, HashingEmbedder())
>>> _ = bible.sync()
>>> def characters_by_role(bible, role):
...     return [row["name"] for row in bible.db.select("characters", {"role": role})]
>>> characters_by_role(bible, "protagonist")
['Ada Vale']
```

**5.**

```python
import tempfile
import time
from pathlib import Path

from minirag.bible import CharacterBible
from minirag.embedders import HashingEmbedder
from minirag.vault import new_character, render

folder = Path(tempfile.mkdtemp())
for i in range(2000):
    character = new_character(f"c{i:04d}.md", f"Character {i}")
    character.sections["Goal"] = f"Goal number {i} on the island. " * 10
    character.sections["Fear"] = f"Fear number {i} of the sea. " * 10
    (folder / character.path).write_text(render(character), encoding="utf-8")
bible = CharacterBible(folder, HashingEmbedder(), index_kind="flat")
for label in ("first sync", "no-change sync"):
    start = time.perf_counter()
    bible.sync()
    print(f"{label}: {time.perf_counter() - start:.2f} s")
path = folder / "c0000.md"
path.write_text(path.read_text() + "\n## Notes\nAn edit.\n", encoding="utf-8")
start = time.perf_counter()
bible.sync()
print(f"after one edit: {time.perf_counter() - start:.2f} s")
```

The first sync is dominated by embedding and indexing every chunk. The second only reads and hashes, and the third re-indexes one file. Use `index_kind="flat"` for a quick run: HNSW inserts are what makes a large first sync slow (§6.3).

**6.** Before saving, hash the file on disk and compare it with the hash recorded when it was read. If they match, write (to a temporary file, then rename, so a crash never leaves half a file). If they differ, the file changed behind the app's back: show both versions, and because sections are separate, offer to keep *mine*, take *theirs*, or merge section by section. Never overwrite silently, and always write back the front-matter keys the app does not know.

## Chapter 15

<a id="chapter-15"></a>

**1.** Qt's text documents count UTF-16 code units; Python counts code points. They agree on any text in the basic plane and disagree after an emoji, which is one Python character and two units:

```pycon
>>> text = "🙂 Ada"
>>> len(text), len(text.encode("utf-16-le")) // 2
(5, 6)
```

A range computed with Python indexes would highlight one character too early for everything after the emoji.

**2.** Qt widgets may only be touched from the GUI thread. A direct call would run `done` on the worker thread, which would update the text areas from the wrong thread: at best a garbled display, at worst a crash. A queued signal is delivered by the GUI thread's event loop, so `done` runs where widgets may be used.

**3.** A program that rewrites the file without changing the text (a formatter, a sync tool, a cloud client touching the file) changes the digest. The user sees the conflict dialog although nothing of theirs is at risk; choosing *Keep my version* is safe. Comparing the *text* instead of the digest would hide such cases, at the cost of reading the file again on every save.

**4.**

```python
# src/minirag/appmodel.py (add to AppModel, public methods, alphabetical)
def delete(self, path: str) -> None:
    """Remove a character's file and its index entry.

    :param path: the character's file, as listed by :meth:`listing`.
    """
    (self.bible.folder / path).unlink()
    self.sync()
```

```python
# tests/test_app.py (add to ModelTests)
def test_delete_removes_file_and_entry(self) -> None:
    model = make_model()
    path = model.listing()[0][0]
    model.delete(path)
    self.assertNotIn(path, [p for p, _ in model.listing()])
    self.assertFalse((model.bible.folder / path).exists())
```

The test uses `make_model` from the same file; the sync after the unlink is what removes the index rows (Chapter 13).

**5.** Group colours become a lookup from a role. The pure part:

```python
def role_index(roles: list[str]) -> list[int]:
    """Number each distinct role in order of appearance.

    >>> role_index(["hero", "foe", "hero"])
    [0, 1, 0]
    """
    seen: dict[str, int] = {}
    return [seen.setdefault(role, len(seen)) for role in roles]
```

`MapView` would use `role_index` instead of `point.group`; the map points would need to carry the role, which means adding a field to `MapPoint`.

**6.** Run the check on a worker thread (as now) but give it a `threading.Event`; the model's loop over characters and pairs checks `event.is_set()` between calls and stops early, returning what it has so far. The Close button sets the event. The model needs a `cancel` parameter (or a small token object) on `check`, and `consistency.check_all` needs to accept it, because a single LLM call cannot be interrupted once started: cancellation takes effect between calls.

---

[🏠 Contents](index.md) · [Next: References →](references.md)
