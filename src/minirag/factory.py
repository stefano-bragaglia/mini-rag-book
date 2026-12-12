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
