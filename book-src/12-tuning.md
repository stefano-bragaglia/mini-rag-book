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

{{code:src/minirag/tuning.py::sweep}}

The sweep that produced the second table of §5.5 is `examples/compare_retrieval.py`; reproduced here for the discussion:

{{out:compare_retrieval}}

## 12.2 Reading a sweep without fooling yourself

* **Noise.** With 14 queries, one query moving up one rank changes MRR by several hundredths. Differences smaller than about 0.05 are not evidence.
* **Overfitting to the benchmark.** If you try 50 configurations and report the best, the winner is partly luck. Keep a *test* part of the benchmark that you look at only at the end ([`Benchmark.split`](05-measuring-retrieval.md#54-building-a-benchmark)).
* **Metric choice.** Tune for the metric your *use* needs: recall@k for RAG, MRR for "I'm feeling lucky".
* **Look at the failures.** The per-query scores of a `Report` show the three or four queries where a configuration loses. Reading them teaches more than the mean.

## 12.3 Fine-tuning the embedder

Fine-tuning adapts a pre-trained model to *your* vocabulary and notion of "relevant" using examples. Two cautions apply before the mechanics: you need *enough* data (hundreds of pairs, not fourteen), and you must evaluate on queries the model has not trained on. The demo set is far too small to improve a good model; the mechanics are shown with it so that you can repeat them with your own manuscript's pairs.

**The data.** Contrastive training wants triples: an **anchor** (a query), a **positive** (a passage that answers it) and optionally a **negative**. The best negatives are *hard negatives*: passages that look relevant but are not, like another character with the same fear. `make_pairs` builds them from the benchmark's training part and the bible's own chunks:

{{code:src/minirag/finetune.py::make_pairs}}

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
>>> pairs = make_pairs(train, bible)
>>> pairs[0].anchor
>>> pairs[0].negative is not None
```

**The command.** `mlx-embeddings-lora` trains from JSON Lines files with a command-line tool. The loss is InfoNCE-style ([van den Oord 2018](references.md#vandenoord2018)): pull each anchor towards its positive, push it away from the negatives. The adapter is trained with LoRA ([Hu 2021](references.md#hu2021)): instead of changing the model's weights, it learns two small low-rank matrices per layer that are *added* to them, which makes training feasible on a laptop and the result a small file you can switch on and off.

{{code:src/minirag/finetune.py::train_command}}

```pycon
>>> from minirag.finetune import train_command
>>> command = train_command("mlx-community/all-MiniLM-L6-v2-4bit", Path("data"), Path("adapters"), iters=200)
>>> " ".join(command[1:])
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
