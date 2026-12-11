"""Measure exact search against HNSW: build time, query time and recall for several search widths."""

import random
import time

from minirag.hnsw import HnswIndex
from minirag.nearest import FlatIndex

N, DIM, QUERIES, K = 3000, 64, 100, 10


def main() -> None:
    """Build both indexes on random vectors and print the comparison."""
    rng = random.Random(42)  # noqa: S311
    vectors = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(N)]
    queries = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(QUERIES)]
    flat = FlatIndex("flat", ["v"])
    hnsw = HnswIndex("hnsw", ["v"], m=16, ef_construction=100, seed=1)
    for name, index in (("flat", flat), ("hnsw", hnsw)):
        start = time.perf_counter()
        for rowid, v in enumerate(vectors):
            index.add(rowid, {"v": v})
        print(f"build {name:<5} {N} x {DIM}: {time.perf_counter() - start:6.2f} s")
    start = time.perf_counter()
    truth = [{r for r, _ in flat.search(q, K)} for q in queries]
    flat_ms = (time.perf_counter() - start) / QUERIES * 1000
    print(f"query flat : {flat_ms:7.2f} ms, recall@{K} = 1.000")
    for ef in (10, 20, 50, 200):
        start = time.perf_counter()
        found = [{r for r, _ in hnsw.search(q, K, ef=ef)} for q in queries]
        ms = (time.perf_counter() - start) / QUERIES * 1000
        recall = sum(len(f & t) for f, t in zip(found, truth, strict=True)) / (QUERIES * K)
        print(f"query hnsw : {ms:7.2f} ms, recall@{K} = {recall:.3f}  (ef={ef}, {flat_ms / ms:.1f}x faster)")


if __name__ == "__main__":
    main()
