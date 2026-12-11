"""Embed text on Apple Silicon with ``mlx-embeddings``: the real embedder (needs ``pip install minirag-book[mlx]``)."""

import importlib
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.vectors import normalize
from minirag.vectors import round32

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.vectors import Vector


class _Outputs(Protocol):
    text_embeds: _Rows


class _Rows(Protocol):
    def tolist(self) -> list[list[float]]: ...


class _Model(Protocol):
    def __call__(self, input_ids: object, *, attention_mask: object) -> _Outputs: ...


class _Tokenizer(Protocol):
    def batch_encode_plus(
        self, texts: Sequence[str], *, return_tensors: str, padding: bool, truncation: bool, max_length: int
    ) -> dict[str, object]: ...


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
