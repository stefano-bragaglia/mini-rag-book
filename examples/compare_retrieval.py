"""Measure keyword, semantic and hybrid retrieval on the demo cast, then sweep chunking and context settings."""

import tempfile
from pathlib import Path

from minirag.bible import CharacterBible
from minirag.demo import benchmark
from minirag.demo import write_demo
from minirag.embedders import HashingEmbedder
from minirag.metrics import evaluate
from minirag.tuning import format_table
from minirag.tuning import sweep


def main() -> None:
    """Print the three modes, then a sweep over ``context`` and ``max_words``."""
    golden = benchmark()
    with tempfile.TemporaryDirectory() as folder:
        write_demo(Path(folder))
        bible = CharacterBible(Path(folder), HashingEmbedder())
        bible.sync()
        for mode in ("keyword", "semantic", "hybrid"):
            report = evaluate(lambda q, k, m=mode: bible.paths(q, k, m), golden, ks=(1, 5))  # type: ignore[misc]
            print(f"{mode:<9} {report.format()}")
        print()

        def build(context: bool, max_words: int, mode: str):  # noqa: ANN202, FBT001
            variant = CharacterBible(Path(folder), HashingEmbedder(), context=context, max_words=max_words)
            variant.sync()
            return lambda q, k: variant.paths(q, k, mode)  # type: ignore[arg-type]

        grid = {"context": [True, False], "max_words": [10, 80], "mode": ["semantic", "hybrid"]}
        print(format_table(sweep(grid, build, golden, ks=(5,)), ["ndcg@5", "recall@5", "mrr"]))


if __name__ == "__main__":
    main()
