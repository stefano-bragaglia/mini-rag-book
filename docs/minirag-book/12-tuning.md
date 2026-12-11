[🏠 Contents](index.md) · [← Previous: Chapter 11 — Measuring RAG](11-measuring-rag.md)

# Chapter 12 — Tuning and Fine-Tuning

With a benchmark in hand, "tuning" is simply: change one thing, measure, keep it if the number improves *and the improvement is bigger than the noise*.

## 12.1 Cheap knobs first

Ordered by cost, the things to try on a retrieval system:

1. **Retrieval mode**: semantic, keyword, hybrid. Free.
2. **Chunk size and context prefix** ([Chapter 8](08-chunking-and-hybrid-search.md)). Needs re-indexing.
3. **Number of passages `k`.** Free.
4. **A better embedding model** ([Chapter 2](02-making-embeddings.md)). A download and a re-index.
5. **Fine-tuning the embedding model** on your own pairs (§12.3). Hours of effort and a risk of overfitting.

`tuning.sweep` automates the first two: it takes a grid of settings, a function that builds a search system from one combination, and the benchmark, and tabulates the result.

```python
# src/minirag/tuning.py (sweep)
def sweep(
    grid: Mapping[str, Sequence[object]],
    build: Callable[..., SearchFunction],
    benchmark: Benchmark,
    ks: Sequence[int] = (1, 5),
) -> list[Trial]:
    """Try every combination of the parameter values, and measure each on the benchmark.

    :param grid: each parameter's name and the values to try.
    :param build: makes a search function from one value per parameter, as keyword arguments.
    :param benchmark: the golden set.
    :param ks: the cut-offs to measure.
    :return: one trial per combination, in grid order.
    """
    names = list(grid)
    return [
        Trial(
            dict(zip(names, values, strict=True)),
            evaluate(build(**dict(zip(names, values, strict=True))), benchmark, ks),
        )
        for values in itertools.product(*grid.values())
    ]
```

The sweep that produced the second table of §5.5 is `examples/compare_retrieval.py`; reproduced here for the discussion:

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

## 12.2 Reading a sweep without fooling yourself

* **Noise.** With 14 queries, one query moving up one rank changes MRR by several hundredths. Differences smaller than about 0.05 are not evidence.
* **Overfitting to the benchmark.** If you try 50 configurations and report the best, the winner is partly luck. Keep a *test* part of the benchmark that you look at only at the end ([`Benchmark.split`](05-measuring-retrieval.md#54-building-a-benchmark)).
* **Metric choice.** Tune for the metric your *use* needs: recall@k for RAG, MRR for "I'm feeling lucky".
* **Look at the failures.** The per-query scores of a `Report` show the three or four queries where a configuration loses. Reading them teaches more than the mean.

## 12.3 Fine-tuning the embedder

Fine-tuning adapts a pre-trained model to *your* vocabulary and notion of "relevant" using examples. Two cautions apply before the mechanics: you need *enough* data (hundreds of pairs, not fourteen), and you must evaluate on queries the model has not trained on. The demo set is far too small to improve a good model; the mechanics are shown with it so that you can repeat them with your own manuscript's pairs.

**The data.** Contrastive training wants triples: an **anchor** (a query), a **positive** (a passage that answers it) and optionally a **negative**. The best negatives are *hard negatives*: passages that look relevant but are not, like another character with the same fear. `make_pairs` builds them from the benchmark's training part and the bible's own chunks:

```python
# src/minirag/finetune.py (make_pairs)
def make_pairs(train: Benchmark, bible: CharacterBible, *, hard_negatives: bool = True) -> list[Pair]:
    """Turn golden-set queries into training pairs, using the bible's own chunks.

    The positive is the best-ranked chunk of a relevant character; the hard negative is the best-ranked
    chunk of a character that is *not* relevant. Pass only the training part of a split, never the test part.

    :param train: the training queries.
    :param bible: the indexed cast.
    :param hard_negatives: whether to add a hard negative to each pair.
    :return: the pairs; queries whose relevant characters have no chunk are skipped.
    """
    pairs = []
    for query in train.queries:
        hits = bible.search(query.text, 30, "semantic")
        positive = next((h.text for h in hits if query.relevant.get(h.path, 0) > 0), None)
        negative = next((h.text for h in hits if query.relevant.get(h.path, 0) <= 0), None) if hard_negatives else None
        if positive:
            pairs.append(Pair(query.text, positive, negative))
    return pairs
```

```pycon
>>> import tempfile
>>> from pathlib import Path
>>> from minirag.bible import CharacterBible
>>> from minirag.demo import write_demo, benchmark
>>> from minirag.embedders import HashingEmbedder
>>> from minirag.finetune import make_pairs
>>> folder = Path(tempfile.mkdtemp())
>>> _ = write_demo(folder)
>>> bible = CharacterBible(folder, HashingEmbedder())
>>> _ = bible.sync()
>>> train, test = benchmark().split(test_share=0.3, seed=0)
>>> len(train.queries), len(test.queries)
(10, 4)
>>> pairs = make_pairs(train, bible)
>>> pairs[0].anchor
'a young thief'
>>> pairs[0].negative is not None
True
```

**The command.** `mlx-embeddings-lora` trains from JSON Lines files with a command-line tool. The loss is InfoNCE-style ([van den Oord 2018](references.md#vandenoord2018)): pull each anchor towards its positive, push it away from the negatives. The adapter is trained with LoRA ([Hu 2021](references.md#hu2021)): instead of changing the model's weights, it learns two small low-rank matrices per layer that are *added* to them, which makes training feasible on a laptop and the result a small file you can switch on and off.

```python
# src/minirag/finetune.py (train_command)
def train_command(
    model: str,
    data_dir: Path,
    adapter_path: Path,
    *,
    iters: int = 600,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
) -> list[str]:
    """Build the ``mlx_embeddings_lora.train`` command line.

    The flags are those documented on the package's PyPI page; run ``--help`` on your installed version to confirm them.

    :param model: the embedding model to start from.
    :param data_dir: the folder holding ``train.jsonl`` and ``valid.jsonl``.
    :param adapter_path: where to save the trained adapter.
    :param iters: the number of training steps.
    :param batch_size: examples per step; the other examples of a batch serve as negatives.
    :param learning_rate: the step size.
    :return: the argument list.
    """
    return [
        sys.executable,
        "-m",
        "mlx_embeddings_lora.train",
        "--model",
        model,
        "--train",
        "--data",
        str(data_dir),
        "--train-type",
        "lora",
        "--train-mode",
        "infonce",
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
        "--adapter-path",
        str(adapter_path),
    ]
```

```pycon
>>> from minirag.finetune import train_command
>>> command = train_command("mlx-community/all-MiniLM-L6-v2-4bit", Path("data"), Path("adapters"), iters=200)
>>> " ".join(command[1:])
'-m mlx_embeddings_lora.train --model mlx-community/all-MiniLM-L6-v2-4bit --train --data data --train-type lora --train-mode infonce --iters 200 --batch-size 16 --learning-rate 5e-05 --adapter-path adapters'
```

`minirag finetune ./cast` writes the training and validation files and prints this command; `--run` executes it.

> **Honesty box.** The module name and flags shown follow the package's documentation at the time of writing, and could not be run here (no Apple Silicon). Run the package's `--help` (the module or entry point your install provides) and compare; `train_command` is the only place to adjust. After training, using the adapter means loading the model with it, which the library documents; the code leaves that step to you because it was not verifiable here.

**The loop.** (1) split the benchmark; (2) measure the base model on the *test* part; (3) train on the *train* part; (4) measure the tuned model on the *test* part; (5) keep it only if the gain is real and larger than the noise of §12.2. A fine-tune that improves train metrics and not test metrics has memorized.

## Questions and exercises

1. Why must `make_pairs` use only the training part of the split?
2. What is a *hard negative*, and why do easy negatives teach little?
3. Why does LoRA make fine-tuning feasible on a laptop? What is stored in an adapter?
4. *Extend:* add a sweep over `k` (3, 5, 8) to `compare_retrieval.py`, with all three metrics.
5. *Measure it:* use five random seeds for `split`, and report mean and spread of recall@5 on the test part for hybrid search. How stable is a 14-query benchmark?
6. *Research:* read the LoRA abstract ([Hu 2021](references.md#hu2021)). By how much does it reduce trainable parameters for GPT-3 175B?

Answers: [Appendix C, Chapter 12](appendix-c-answers.md#chapter-12).

---

[🏠 Contents](index.md) · [Next: Chapter 13 — The Vault →](13-the-vault.md)
