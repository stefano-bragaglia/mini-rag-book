"""Choose an embedder from a short text such as ``hashing:512`` or ``mlx:mlx-community/all-MiniLM-L6-v2-4bit``."""

from typing import TYPE_CHECKING

from minirag.embedders import HashingEmbedder

if TYPE_CHECKING:
    from minirag.embedders import Embedder

DEFAULT_MLX_MODEL = "mlx-community/all-MiniLM-L6-v2-4bit"


def make_embedder(spec: str) -> Embedder:
    """Build an embedder from its specification.

    >>> make_embedder("hashing:128").dim
    128

    :param spec: ``hashing``, ``hashing:<dim>``, ``mlx`` (the default model) or ``mlx:<model id>``.
    :return: the embedder.
    :raises ValueError: if the specification is not understood.
    :raises ImportError: for ``mlx`` if ``mlx-embeddings`` is not installed.
    """
    kind, _, argument = spec.partition(":")
    if kind == "hashing":
        return HashingEmbedder(int(argument) if argument else 256)
    if kind == "mlx":
        from minirag.mlx_backend import MlxEmbedder  # noqa: PLC0415 - imported late: it needs Apple Silicon

        return MlxEmbedder(argument or DEFAULT_MLX_MODEL)
    raise ValueError(f"unknown embedder {spec!r}: use hashing[:dim] or mlx[:model]")
