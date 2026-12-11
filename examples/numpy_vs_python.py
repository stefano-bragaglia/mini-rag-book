"""Compare scoring one query against 20 000 vectors in pure Python and in numpy (run with ``uv run --with numpy``)."""

import math
import random
import time

N, DIM = 20_000, 384


def main() -> None:
    """Time both ways of computing 20 000 dot products."""
    rng = random.Random(0)  # noqa: S311
    vectors = [tuple(rng.gauss(0, 1) for _ in range(DIM)) for _ in range(N)]
    query = tuple(rng.gauss(0, 1) for _ in range(DIM))
    start = time.perf_counter()
    scores = [math.sumprod(query, v) for v in vectors]
    python_ms = (time.perf_counter() - start) * 1000
    print(f"pure Python (math.sumprod): {python_ms:8.1f} ms for {N} x {DIM}")
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        print("numpy is not installed: run `uv run --with numpy python -m examples.numpy_vs_python`")
        return
    matrix = np.array(vectors, dtype=np.float32)
    start = time.perf_counter()
    fast = matrix @ np.array(query, dtype=np.float32)
    numpy_ms = (time.perf_counter() - start) * 1000
    print(f"numpy (matrix @ vector)   : {numpy_ms:8.1f} ms  ({python_ms / numpy_ms:.0f}x faster)")
    print(
        f"largest difference between the two: {max(abs(a - float(b)) for a, b in zip(scores, fast, strict=True)):.4f}"
    )


if __name__ == "__main__":
    main()
