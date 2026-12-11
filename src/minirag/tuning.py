"""Compare retrieval settings systematically: sweep a grid of parameters and rank the results."""

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.metrics import evaluate

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from minirag.metrics import Benchmark
    from minirag.metrics import Report
    from minirag.metrics import SearchFunction


@dataclass(frozen=True)
class Trial:
    """Hold one configuration and how it scored.

    :param params: the parameter values used.
    :param report: the scores on the benchmark.
    """

    params: dict[str, object]
    report: Report


def best(trials: Sequence[Trial], metric: str) -> Trial:
    """Return the trial with the highest score on ``metric``; the first one wins ties.

    :param trials: at least one trial.
    :param metric: a metric name such as ``ndcg@5``.
    :return: the best trial.
    :raises ValueError: if there are no trials.
    """
    if not trials:
        raise ValueError("no trials")
    return max(trials, key=lambda trial: trial.report.scores[metric])


def format_table(trials: Sequence[Trial], metrics: Sequence[str]) -> str:
    """Render trials as a text table, best first by the first metric.

    :param trials: the trials.
    :param metrics: the metric names to show; the first one orders the rows.
    :return: a table with one row per trial.
    """
    rows = sorted(trials, key=lambda t: t.report.scores[metrics[0]], reverse=True)
    lines = [f"{'configuration':<44}" + "".join(f"{m:>12}" for m in metrics)]
    lines += [
        f"{', '.join(f'{k}={v}' for k, v in t.params.items()):<44}"
        + "".join(f"{t.report.scores[m]:>12.3f}" for m in metrics)
        for t in rows
    ]
    return "\n".join(lines)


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
