"""Prepare training pairs and build the command that fine-tunes an embedding model with mlx-embeddings-lora."""

import json
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from minirag.bible import CharacterBible
    from minirag.metrics import Benchmark


@dataclass(frozen=True)
class Pair:
    """Hold one training example for contrastive learning.

    :param anchor: the query.
    :param positive: a passage that answers it.
    :param negative: a passage that looks relevant but is not (a *hard negative*); ``None`` to let training
        use the other examples of the batch as negatives.
    """

    anchor: str
    positive: str
    negative: str | None = None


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


def run(command: Sequence[str]) -> int:
    """Run a training command, streaming its output to the terminal.

    :param command: the argument list, for example from :func:`train_command`.
    :return: the exit status.
    """
    return subprocess.run(command, check=False).returncode  # noqa: S603


def write_pairs(pairs: Sequence[Pair], path: Path) -> None:
    """Write pairs as JSON Lines, in the format ``mlx-embeddings-lora`` reads.

    :param pairs: the training pairs.
    :param path: the file to write.
    """
    lines = []
    for pair in pairs:
        record = {"anchor": pair.anchor, "positive": pair.positive}
        if pair.negative:
            record["negative"] = pair.negative
        lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
