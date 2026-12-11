[🏠 Contents](index.md) · [← Previous: Chapter 4 — Similarity Search](04-similarity-search.md)

# Chapter 5 — Measuring Retrieval

A search that looks good on three examples is not a good search. To tune anything (the model, the chunk size, the index) you need a number that goes up when retrieval gets better. This chapter builds that number, then shows how to build the *benchmark* it is computed on.

## 5.1 Relevance and the golden set

A **golden set** (or *benchmark*) is a list of queries, each with the items that *should* be found. For the character bible:

```json
{"id": "q3", "text": "who feels guilty about a drowned sibling?", "relevant": {"ada.md": 2, "noor.md": 1}}
```

The `relevant` map gives each right answer a **grade**: 2 for "exactly what I want", 1 for "also acceptable", absent for "wrong". Binary judgements (relevant or not) are simpler; grades let us tell a perfect ranking from a merely acceptable one.

```pycon
>>> from minirag.metrics import Query, Benchmark
>>> q = Query("q1", "who bribes officials?", {"marek.md": 2})
>>> Benchmark((q,)).queries[0].relevant
{'marek.md': 2}
```

A benchmark is stored as JSON Lines, one query per line, so it diffs well in Git and can be written by hand.

## 5.2 The metrics

Take one query and the ranked list a system returned. Five numbers matter.

**Recall@k.** Of all the relevant items, what fraction is in the top *k*? It answers "did we find it at all?".

**Precision@k.** Of the top *k* returned, what fraction is relevant? It answers "how much junk did the user wade through?". With one relevant item, precision@5 can be at most 0.2: low numbers there are *not* a failure.

**MRR (mean reciprocal rank).** 1/rank of the *first* relevant item, averaged over queries. It rewards putting a right answer at the top, and it is the right measure when the user wants one answer.

**MAP (mean average precision).** For each relevant item, take the precision at the point it was found, then average. It rewards getting *all* relevant items high.

**nDCG@k (normalized discounted cumulative gain).** Takes grades into account and discounts lower ranks logarithmically; it is divided by the best possible score so that 1.0 means a perfect ranking ([Järvelin 2002](references.md#jarvelin2002)).

The implementations are short:

```python
# src/minirag/metrics.py (recall_at_k)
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
```

```python
# src/minirag/metrics.py (reciprocal_rank)
def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, int]) -> float:
    """Return ``1 / rank`` of the first relevant item.

    >>> reciprocal_rank(["x", "a"], {"a": 1})
    0.5

    :param ranked: the retrieved ids, best first.
    :param relevant: the relevant ids.
    :return: the reciprocal rank; 0.0 if none was retrieved.
    """
    return next((1 / rank for rank, item in enumerate(ranked, start=1) if relevant.get(item, 0) > 0), 0.0)
```

```python
# src/minirag/metrics.py (ndcg_at_k)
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
```

```pycon
>>> from minirag.metrics import recall_at_k, precision_at_k, reciprocal_rank, average_precision, ndcg_at_k
>>> ranked = ["noor", "ada", "marek", "ines"]
>>> relevant = {"ada": 2, "marek": 1}
>>> recall_at_k(ranked, relevant, 2)
0.5
>>> precision_at_k(ranked, relevant, 2)
0.5
>>> reciprocal_rank(ranked, relevant)
0.5
>>> round(average_precision(ranked, relevant), 3)
0.583
>>> round(ndcg_at_k(ranked, relevant, 3), 3)
0.67
>>> ndcg_at_k(["ada", "marek", "noor"], relevant, 3)
1.0
```

Check the first rows by hand: the top 2 are `noor` (wrong) and `ada` (right), so one of two relevant items was found (recall 0.5) and one of the two returned is relevant (precision 0.5). The first right answer is at rank 2, so MRR is 0.5. Putting `ada` first and `marek` second gives nDCG 1.0.

## 5.3 Evaluating a system

A "system" is any function that takes a query and a count and returns ids. `evaluate` runs every query through it and averages:

```python
# src/minirag/metrics.py (evaluate)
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
```

Because it takes a plain function, the same harness measures BM25, the embedding search, their combination, and later a whole RAG pipeline's retrieval step. It returns the *per-query* scores too, which is where the useful work happens: the mean says that something is wrong; the per-query list says *which* queries fail, and those are what you read.

## 5.4 Building a benchmark

Metrics are only as good as the golden set. Here is the method the project's own benchmark follows (`demo.py`: 8 invented characters and 14 queries, listed in [Appendix B](appendix-b-complete-code.md#srcminiragdemopy)).

1. **Write queries the way a user would**, not the way the documents are written. If a query copies a sentence from its answer, you are testing string matching. The demo includes both kinds, on purpose: "who takes bribes?" (shares a word) and "who is afraid of the sea?" (does not).
2. **Judge relevance from the documents, by hand, before running any system.** Judging after you see a system's output biases the set towards that system. Use grade 2 for the best answer and 1 for acceptable ones.
3. **Cover the failure modes you care about**: paraphrases, names, negations, queries with several right answers, queries with none.
4. **Keep it small and honest.** Fourteen queries is enough to tell a 0.3 system from a 0.8 one, and not enough to tell 0.70 from 0.72. Report the count; never claim a decimal the data cannot carry. Chapter 12 returns to this.
5. **Split it.** Anything you *tune on* (chunk size, thresholds) or *train on* (Chapter 12) must be kept apart from the part you report on.
6. **Version it**, next to the data it describes. A benchmark that silently changes makes every old number meaningless.

When you have no labels, you can *bootstrap* a benchmark: ask a language model to write a question each passage answers, then review the pairs by hand. Reviewing is the step that makes it a benchmark rather than a guess; it is also where you discover that two characters are near-duplicates.

Public benchmarks such as BEIR ([Thakur 2021](references.md#thakur2021)) and MTEB ([Muennighoff 2022](references.md#muennighoff2022)) measure *general* quality across many domains, and are the reason embedding models are comparable. They tell you which models are worth trying, not which one is best for a novelist's cast, which is why this project also has its own.

## 5.5 Reading the first results

The three retrieval modes of the character bible ([Chapter 8](08-chunking-and-hybrid-search.md) builds them) on the 14-query demo benchmark, using the dependency-free embedder:

```text
keyword   mrr=0.729  map=0.645  recall@1=0.500  precision@1=0.643  ndcg@1=0.643  recall@5=0.857  precision@5=0.214  ndcg@5=0.740
semantic  mrr=0.645  map=0.598  recall@1=0.429  precision@1=0.571  ndcg@1=0.536  recall@5=0.821  precision@5=0.214  ndcg@5=0.662
hybrid    mrr=0.713  map=0.677  recall@1=0.429  precision@1=0.571  ndcg@1=0.571  recall@5=0.964  precision@5=0.243  ndcg@5=0.766

configuration                                     ndcg@5    recall@5         mrr
context=True, max_words=80, mode=hybrid            0.766       0.964       0.713
context=False, max_words=80, mode=hybrid           0.763       0.964       0.710
context=True, max_words=10, mode=hybrid            0.760       0.893       0.729
context=False, max_words=10, mode=hybrid           0.756       0.893       0.729
context=False, max_words=80, mode=semantic         0.672       0.821       0.650
context=True, max_words=80, mode=semantic          0.662       0.821       0.645
context=True, max_words=10, mode=semantic          0.658       0.750       0.661
context=False, max_words=10, mode=semantic         0.608       0.679       0.595
```

(The first block compares the modes; the second varies chunk size and context. Both were produced by `examples/compare_retrieval.py` and are the output of a real run, identical across repeated runs.)

**A caution about depth.** MRR and MAP are computed over the *returned list*, whose length is the largest cut-off passed to `evaluate`. The listing above used cut-offs 1 and 5 (lists of 5); `minirag eval` uses 1, 5 and 10, so its semantic row reads `mrr=0.669 map=0.633` instead of `0.645` and `0.598`, because relevant items at ranks 6 to 10 now count. Compare numbers only between runs with the same cut-offs, and say which you used.

What do the numbers say, and what do they not?

* **Hybrid has the best recall@5** (0.964 against 0.857 and 0.821): it finds nearly every relevant character within the first five. That is the number a RAG pipeline cares about, since it feeds the top few passages to a model.
* **Keyword is best at the very top** (MRR 0.729, recall@1 0.500). With a *lexical* stand-in embedder that is no surprise, and a real model changes the picture.
* **Precision@5 looks poor everywhere** (0.2 to 0.24). With mostly one relevant answer per query it cannot exceed about 0.2 to 0.3: a reminder to read each metric against its ceiling.
* **With 14 queries, differences below about 0.05 are noise.** hybrid's recall@5 lead is the only difference here that deserves attention.

This is a *baseline*: the numbers a real embedding model has to beat. Run the same script after switching to `mlx` in [Appendix A](appendix-a-setup.md).

## Questions and exercises

1. A system returns 10 results and the one relevant item is at rank 4. What are recall@3, recall@5, precision@5, MRR and nDCG@5 (binary relevance)?
2. Why can precision@5 never reach 1.0 for a query with a single relevant item, and why is that not a defect in the system?
3. Give one query where MRR is the better metric and one where recall@k is.
4. *Extend:* add `hit_rate_at_k` (1 if any relevant item is in the top *k*, else 0) and evaluate with it. How does it relate to recall@k when there is one relevant item?
5. *Measure it:* write five new queries for the demo cast, judge them by hand *before* running anything, add them to a copy of the benchmark and re-run the three modes. Do the conclusions change?
6. *Research:* read the abstract of BEIR ([Thakur 2021](references.md#thakur2021)). What does "zero-shot" mean there, and why is it relevant to choosing an embedding model for a niche domain like fiction?

Answers: [Appendix C, Chapter 5](appendix-c-answers.md#chapter-5).

---

[🏠 Contents](index.md) · [Next: Chapter 6 — Fast Search: HNSW →](06-fast-search-hnsw.md)
