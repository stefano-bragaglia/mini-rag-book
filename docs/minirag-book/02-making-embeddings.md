[🏠 Contents](index.md) · [← Previous: Chapter 1 — What an Embedding Is](01-what-is-an-embedding.md)

# Chapter 2 — Making Embeddings

Where do the vectors come from? This chapter surveys the main ways to turn text into vectors, explains what each is good and bad at, and says which ones this project uses and why. Then it builds the common interface that lets the rest of the book ignore the answer.

## 2.1 A tour of methods

**Counting words (bag of words, TF-IDF).** One dimension per vocabulary word; the value is how often the word appears, perhaps weighted so that rare words count more (TF-IDF). The vectors are huge (one entry per word of the language) and sparse, and they know nothing about meaning. BM25 ([Robertson 2009](references.md#robertson2009)) is the best-known refinement, and it remains a strong baseline: on the BEIR benchmark ([Thakur 2021](references.md#thakur2021)) it was competitive with early neural retrievers.

**Feature hashing.** Squeeze the bag of words into a fixed number of buckets by hashing each word to a bucket number (and a sign). The vector has a fixed, small size and needs no vocabulary and no training, at the cost of occasional collisions. It is still lexical. We use it as our dependency-free embedder.

**Static word vectors (word2vec, GloVe).** A table that gives every word a learned dense vector ([Mikolov 2013](references.md#mikolov2013)). A text is the average of its words' vectors. This captures synonyms ("sailor" ≈ "mariner") but not word order or context, and cannot tell "bank" the river edge from "bank" the institution.

**Transformer encoders (BERT and descendants).** A neural network reads the whole text with attention, so every word's representation depends on its context. To get *one* vector for the text, the token vectors are pooled (averaged, or the first token is taken). Plain BERT vectors are poor for similarity; **Sentence-BERT** ([Reimers 2019](references.md#reimers2019)) fixed this by training the encoder on pairs of related sentences. Models such as MiniLM and BGE descend from this recipe and produce 384 to 1024 numbers per text. They are small enough to run on a laptop.

**Contrastive training.** How are those models trained? On pairs (a query, a passage that answers it). The loss, *InfoNCE* ([van den Oord 2018](references.md#vandenoord2018)), pulls the pair together and pushes the query away from the *other* passages in the same batch. Quality depends heavily on how hard the wrong passages (the *negatives*) are. [Chapter 12](12-tuning.md) uses exactly this to adapt a model to your cast.

**Large-language-model embedders.** Recent models (for instance the Qwen3 embedding family) start from a decoder LLM and train it with the same contrastive objective. They are larger (hundreds of millions to billions of parameters), accept longer texts and follow *instructions* ("Represent this question for finding a character"), and often rank higher on benchmarks such as MTEB ([Muennighoff 2022](references.md#muennighoff2022)).

**Hosted APIs.** Providers sell embeddings by the million tokens. Convenient, but your manuscript leaves your machine and the model can change under you. We deliberately leave them out (see [§2.5](#25-keeping-the-door-open)).

**Multimodal models.** Some models embed text and images into one space, so a portrait and a description can be compared. Powerful, and a natural follow-up for a character bible with portraits, but outside this book's scope.

| Method | Size of vector | Knows meaning? | Needs | Used here |
|---|---|---|---|---|
| TF-IDF / BM25 | vocabulary-sized, sparse | no | nothing | BM25 as a baseline and half of hybrid search ([Ch. 8](08-chunking-and-hybrid-search.md)) |
| Feature hashing | fixed, small | no | nothing | the default test embedder |
| word2vec | 100–300 | words only | a vector table | no |
| Sentence encoders | 384–1024 | yes | a model (~100 MB) | **yes**, via MLX |
| LLM embedders | 1024+ | yes, instructable | a model (~0.5 GB and up) | an option |
| API | varies | yes | network, keys | no |

## 2.2 What we chose

Two embedders, behind one interface:

* `HashingEmbedder`: pure Python, instant, deterministic. It makes the whole book runnable and testable anywhere, and it is the *lexical baseline* every real model must beat.
* `MlxEmbedder`: a sentence-encoder model running on the Apple GPU through `mlx-embeddings`. It is the one to use for real work where MLX runs.

The default model is `mlx-community/Qwen3-Embedding-0.6B-8bit` (about 650 MB, 1024 dimensions). It replaced `mlx-community/all-MiniLM-L6-v2-4bit`, the model in the `mlx-embeddings` README, after a test on the demo cast: for "who has financial issues?" MiniLM put the three relevant chunks of Captain Noor Farouk at 0.273, 0.161 and 0.118 among unrelated ones at 0.12 to 0.16, so no cutoff could separate them, while Qwen3 put all of them in the top four (0.454, 0.425, 0.406) and the unrelated ones lower. It is one cast and two questions: which model is best *for your characters* is an empirical question, and that is what the benchmark is for ([Chapter 5](05-measuring-retrieval.md)). Another worth trying is `BAAI/bge-small-en-v1.5`.

> **Box — mlx-embeddings and mlx-embeddings-lora**
>
> **MLX** is Apple's array framework for Apple Silicon: it runs on the GPU and uses the unified memory of the M-series chips, so a 32 GB MacBook can hold models without copying them between CPU and GPU.
>
> **`mlx-embeddings`** loads embedding models (BERT, ModernBERT, XLM-RoBERTa and Qwen3 architectures among others) from the Hugging Face Hub and runs them with MLX. You tokenize, call the model and read `text_embeds`, the pooled and normalized embedding. It is licensed **GPL v3**, which is why this project is GPL v3 too (see [the licensing note](index.md#licenses)).
>
> ```python
> from mlx_embeddings.utils import load
>
> model, tokenizer = load("mlx-community/all-MiniLM-L6-v2-4bit")
> inputs = tokenizer.batch_encode_plus(
>     ["I like reading", "She loves books"],
>     return_tensors="mlx", padding=True, truncation=True, max_length=512,
> )
> outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
> outputs.text_embeds  # one pooled, normalized vector per text
> ```
>
> **`mlx-embeddings-lora`** trains such models further on your own pairs, with LoRA ([Hu 2021](references.md#hu2021)) or full fine-tuning, and contrastive losses (`infonce`, `mnr`, `triplet`, `nt_xent`, `gist`). Its data is plain JSON Lines with an `anchor` and a `positive` per line, and an optional `negative`. [Chapter 12](12-tuning.md) uses it. It is MIT-licensed and built on `mlx-embeddings`.
>
> `uv sync` installs both on a machine where MLX is available, in the variant that fits it ([Appendix A](appendix-a-setup.md)).

## 2.3 The interface

The rest of the code never mentions a model. It talks to anything with this shape:

```python
# src/minirag/embedders.py (Embedder)
class Embedder(Protocol):
    """Describe anything that turns text into vectors.

    Many retrieval models want queries and documents prepared differently
    (a query prefix, for example), so the two have separate methods.

    :ivar name: an identifier of the model, used to keep stored vectors apart.
    :ivar dim: the length of every vector.
    """

    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages that will be stored and searched.

        :param texts: the passages.
        :return: one unit-length vector per text, in order.
        """
        ...

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed questions that will be matched against stored passages.

        :param texts: the queries.
        :return: one unit-length vector per text, in order.
        """
        ...
```

Two details deserve a comment. First, **queries and documents have separate methods**, because many retrieval models want a different treatment: a BGE query, for instance, is usually prefixed with an instruction while a passage is not. An embedder that does not care simply uses the same code twice. Second, the contract says **unit length**: every implementation normalizes, so the database can use the dot product.

## 2.4 The two implementations

The dependency-free one first. Each word and each pair of neighbouring words is hashed to one of `dim` buckets, with a sign that keeps collisions unbiased:

```python
# src/minirag/embedders.py (HashingEmbedder)
class HashingEmbedder:
    """Embed text by feature hashing: every word and word pair adds to one of ``dim`` buckets.

    No model and no download: the vector is a bag of words squeezed into a fixed size, so
    texts that *share words* are close and texts that merely *mean* the same are not. That
    is exactly the limit that real embedding models remove; see Chapter 2.

    >>> e = HashingEmbedder(dim=64)
    >>> a, b = e.embed_documents(["the old sailor", "a young sailor"])
    >>> len(a), round(sum(x * x for x in a), 6)
    (64, 1.0)

    :param dim: the vector size; 256 by default.
    :param bigrams: whether pairs of neighbouring words count as features too; ``True`` by default.
    :raises ValueError: if ``dim`` is less than 8.
    """

    def __init__(self, dim: int = 256, *, bigrams: bool = True) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.bigrams = bigrams
        self.name = f"hashing-{dim}{'-bi' if bigrams else ''}"

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages; see :class:`Embedder`.

        :param texts: the passages.
        :return: one unit-length vector per text; a text without words gets a fixed unit vector.
        """
        return [self._embed(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed queries the same way as documents, since hashing needs no prefix.

        :param texts: the queries.
        :return: one unit-length vector per text.
        """
        return [self._embed(text) for text in texts]

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        return number % self.dim, 1.0 if (number >> 63) & 1 else -1.0  # the sign keeps collisions unbiased

    def _embed(self, text: str) -> Vector:
        words = tokenize(text)
        features = list(words)
        if self.bigrams:
            features += [f"{a} {b}" for a, b in pairwise(words)]
        values = [0.0] * self.dim
        for feature in features:
            bucket, sign = self._bucket(feature)
            values[bucket] += sign
        if not any(values):
            values[0] = 1.0
        return round32(normalize(values))
```

And the MLX one, a thin shell around the README's recipe. It is imported only when asked for, so nothing else in the book needs MLX:

```python
# src/minirag/mlx_backend.py (MlxEmbedder)
class MlxEmbedder:
    """Embed text with any model that ``mlx-embeddings`` can load (BERT, ModernBERT, Qwen3...).

    The model is downloaded from the Hugging Face Hub on first use. Vectors are normalized to unit length.

    :param model_id: a Hugging Face model id, for example ``mlx-community/all-MiniLM-L6-v2-4bit``.
    :param query_prefix: text put before every query; some models need an instruction here.
    :param document_prefix: text put before every document.
    :param max_length: the most tokens per text; longer texts are cut.
    :param batch_size: how many texts to embed at once.
    :raises ImportError: if ``mlx-embeddings`` is not installed.
    """

    def __init__(
        self,
        model_id: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        utils = importlib.import_module("mlx_embeddings.utils")
        self._model: _Model
        self._tokenizer: _Tokenizer
        self._model, self._tokenizer = utils.load(model_id)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.max_length = max_length
        self.batch_size = batch_size
        self.name = "mlx-" + model_id.replace("/", "_")
        self.dim = len(self._encode(["dimension probe"])[0])

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages; see :class:`~minirag.embedders.Embedder`.

        :param texts: the passages.
        :return: one unit-length vector per text.
        """
        return self._encode([self.document_prefix + t for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> list[Vector]:
        """Embed queries; see :class:`~minirag.embedders.Embedder`.

        :param texts: the queries.
        :return: one unit-length vector per text.
        """
        return self._encode([self.query_prefix + t for t in texts])

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self._tokenizer.batch_encode_plus(
                batch, return_tensors="mlx", padding=True, truncation=True, max_length=self.max_length
            )
            outputs = self._model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
            vectors += [round32(normalize(tuple(row))) for row in outputs.text_embeds.tolist()]
        return vectors
```

Choosing between them is one line, handled by a small factory that the command line also uses:

```python
# src/minirag/factory.py
"""Choose an embedder from a short text such as ``hashing:512`` or ``mlx:mlx-community/Qwen3-Embedding-0.6B-8bit``."""

import warnings
from typing import TYPE_CHECKING

from minirag.embedders import HashingEmbedder

if TYPE_CHECKING:
    from minirag.embedders import Embedder

DEFAULT_MLX_MODEL = "mlx-community/Qwen3-Embedding-0.6B-8bit"


def make_embedder(spec: str) -> Embedder:
    """Build an embedder from its specification.

    >>> make_embedder("hashing:128").dim
    128

    :param spec: ``hashing``, ``hashing:<dim>``, ``mlx`` (the default model), ``mlx:<model id>``, or ``auto``: MLX if it
        works on this machine, otherwise the hashing embedder, with a warning.
    :return: the embedder.
    :raises ValueError: if the specification is not understood.
    :raises ImportError: for ``mlx`` if MLX is not installed on this platform.
    """
    kind, _, argument = spec.partition(":")
    if kind == "auto":
        return _auto_embedder()
    if kind == "hashing":
        return HashingEmbedder(int(argument) if argument else 256)
    if kind == "mlx":
        return _mlx_embedder(argument or DEFAULT_MLX_MODEL)
    raise ValueError(f"unknown embedder {spec!r}: use auto, hashing[:dim] or mlx[:model]")


def _mlx_embedder(model: str) -> Embedder:
    from minirag.mlx_backend import MlxEmbedder  # noqa: PLC0415 - imported late: MLX is not available everywhere

    try:
        return MlxEmbedder(model)
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0].startswith("mlx"):
            raise ImportError(
                f"MLX is not installed here (`{error.name}`): it needs Apple Silicon, or Linux with the CPU or CUDA build"
            ) from error
        raise


def _auto_embedder() -> Embedder:
    try:
        return _mlx_embedder(DEFAULT_MLX_MODEL)
    except Exception as error:  # noqa: BLE001 - any failure (no MLX, no network for the first download) means: fall back
        warnings.warn(
            f"the MLX embedder is not available ({error}); using the hashing embedder, which only matches words "
            "the question and the text share",
            stacklevel=3,
        )
        return HashingEmbedder()
```

```pycon
>>> from minirag.factory import make_embedder
>>> e = make_embedder("hashing:128")
>>> e.name, e.dim
('hashing-128-bi', 128)
>>> v = e.embed_queries(["who is afraid of the sea?"])[0]
>>> len(v)
128
```

**Honesty box.** `MlxEmbedder` was written from the `mlx-embeddings` documentation and could not be executed where this book was written. Its test is deliberately thin: you run it in [Appendix A](appendix-a-setup.md) with a one-line check (the vector has the dimension you expect, and `cosine` of two paraphrases beats `cosine` of two unrelated sentences). If the library's interface has changed, `_encode` is the only method to adjust.

## 2.5 Keeping the door open

You asked for a local-first system that is free of vendors, and that is what the code does. But the `Embedder` protocol is all a hosted API would need: a small class that calls the provider and returns normalized vectors, plus a line in the factory. Nothing else in the book would change. The same holds for language models ([Chapter 9](09-local-llms.md)).

## Questions and exercises

1. Why must the vectors of an index all come from the *same* model? What breaks if you embed documents with one model and queries with another of the same dimension?
2. `HashingEmbedder` gives a text with no words a fixed unit vector. Why not return the zero vector?
3. Explain why feature hashing needs a *sign* per word.
4. *Extend:* add a `char_ngrams` option to `HashingEmbedder` that also hashes every 3-character sequence of each word. What kind of query does it help (hint: misspellings)? Show a session.
5. *Measure it:* for texts of 5, 50 and 500 words, time `embed_documents` of 1,000 texts with `HashingEmbedder`. How does the time grow?

Answers: [Appendix C, Chapter 2](appendix-c-answers.md#chapter-2).

---

[🏠 Contents](index.md) · [Next: Chapter 3 — Vectors in minidb →](03-vectors-in-minidb.md)
