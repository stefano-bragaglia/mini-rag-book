"""Run the character bible from a terminal: ``python -m minirag --help``."""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from minirag import consistency
from minirag import finetune
from minirag.appmodel import AppModel
from minirag.appmodel import describe_answer
from minirag.bible import CharacterBible
from minirag.demo import benchmark as demo_benchmark
from minirag.demo import write_demo
from minirag.factory import make_embedder
from minirag.llm import LlmError
from minirag.llm import OpenAiChat
from minirag.metrics import Benchmark
from minirag.metrics import evaluate

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from minirag.bible import SyncReport


type Command = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run a command.

    :param argv: the arguments; ``None`` (the default) means ``sys.argv[1:]``.
    :return: the exit status.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (LlmError, FileNotFoundError, KeyError, ValueError, ImportError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _bible(args: argparse.Namespace, *, llm: bool = False) -> CharacterBible:
    return _synced(args, llm=llm)[0]


def _synced(args: argparse.Namespace, *, llm: bool = False) -> tuple[CharacterBible, SyncReport]:
    state = None if args.no_state else Path(args.state) if args.state else Path(args.vault) / ".minirag"
    model = (
        OpenAiChat(args.llm_url, args.llm_model, thinking_tokens=args.llm_thinking_tokens, think=args.llm_think)
        if llm
        else None
    )
    bible = CharacterBible(
        Path(args.vault), make_embedder(args.embedder), llm=model, state_dir=state, index_kind=args.index
    )
    report = bible.sync()
    for path, problems in report.problems.items():
        print(f"warning: {path}: {'; '.join(problems)}", file=sys.stderr)
    return bible, report


def _app(args: argparse.Namespace) -> int:
    from minirag.ui.app import run  # noqa: PLC0415 - imported late: Qt is only needed for the window

    return run(AppModel(_bible(args, llm=True)))


def _ask(args: argparse.Namespace) -> int:
    answer = _bible(args, llm=True).ask(args.question, args.k)
    print(describe_answer(answer))
    if answer.invalid:
        print(f"warning: the answer cites sources that do not exist: {list(answer.invalid)}", file=sys.stderr)
    return 0


def _check(args: argparse.Namespace) -> int:
    bible = _bible(args, llm=True)
    assert bible.llm is not None
    issues = consistency.check_all(bible.llm, bible)
    for issue in issues:
        print(f"{' + '.join(issue.characters)}: {issue.description}")
    print(f"{len(issues)} issue(s)")
    return 0


def _demo(args: argparse.Namespace) -> int:
    files = write_demo(Path(args.vault))
    print(f"wrote {len(files)} files to {args.vault}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    bible = _bible(args)
    golden = Benchmark.load(Path(args.benchmark)) if args.benchmark else demo_benchmark()
    for mode in ("keyword", "semantic", "hybrid"):
        report = evaluate(lambda q, k, m=mode: bible.paths(q, k, m), golden)  # type: ignore[misc]
        print(f"{mode:<9} {report.format()}")
    return 0


def _finetune(args: argparse.Namespace) -> int:
    bible = _bible(args)
    golden = Benchmark.load(Path(args.benchmark)) if args.benchmark else demo_benchmark()
    train, test = golden.split(seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    finetune.write_pairs(finetune.make_pairs(train, bible), out / "train.jsonl")
    finetune.write_pairs(finetune.make_pairs(test, bible, hard_negatives=False), out / "valid.jsonl")
    test.save(out / "test-queries.jsonl")
    command = finetune.train_command(args.model, out, out / "adapter")
    print(" ".join(command))
    return finetune.run(command) if args.run else 0


def _map(args: argparse.Namespace) -> int:
    for point in sorted(_bible(args).cast_map(args.groups), key=lambda p: (p.group, p.name)):
        print(f"group {point.group}  ({point.x:+.2f}, {point.y:+.2f})  {point.name}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minirag", description="Search and question a folder of character files.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("vault", help="the folder of Markdown character files")
    common.add_argument(
        "--embedder",
        default="auto",
        help="auto, hashing[:dim] or mlx[:model-id] (default: auto: MLX if it works, else hashing)",
    )
    common.add_argument(
        "--state", help="the folder that keeps the embeddings and index between runs (default: .minirag in the vault)"
    )
    common.add_argument("--no-state", action="store_true", help="keep them in memory only: rebuilt on every run")
    common.add_argument("--index", default="hnsw", choices=["hnsw", "flat", "none"])
    common.add_argument(
        "--llm-url", default="http://127.0.0.1:8080/v1", help="an OpenAI-compatible server, e.g. mlx_lm.server"
    )
    common.add_argument("--llm-model", default="default_model")
    common.add_argument("--llm-think", action="store_true", help="let a model that can think do so (slower)")
    common.add_argument(
        "--llm-thinking-tokens", type=int, default=4096, help="extra tokens for models that think before answering"
    )
    sub.add_parser("demo", help="write a demo cast and golden set into VAULT").add_argument("vault")
    sub.add_parser("app", parents=[common], help="open the Character Bible window")
    sub.add_parser("sync", parents=[common], help="index the vault and report what changed")
    search = sub.add_parser("search", parents=[common], help="find the best-matching chunks")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--mode", default="auto", choices=["auto", "semantic", "keyword", "hybrid"])
    similar = sub.add_parser("similar", parents=[common], help="find characters like one character")
    similar.add_argument("path")
    similar.add_argument("-k", type=int, default=5)
    ask = sub.add_parser("ask", parents=[common], help="answer a question with a local LLM, citing sources")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    sub.add_parser("check", parents=[common], help="look for contradictions with a local LLM")
    evaluation = sub.add_parser("eval", parents=[common], help="measure retrieval on a golden set")
    evaluation.add_argument("--benchmark", help="a benchmark .jsonl; the demo set by default")
    cast = sub.add_parser("map", parents=[common], help="group characters and place them on a map")
    cast.add_argument("--groups", type=int, default=3)
    tune = sub.add_parser("finetune", parents=[common], help="prepare data and the command to fine-tune the embedder")
    tune.add_argument("--benchmark")
    tune.add_argument("--out", default="finetune-data")
    tune.add_argument("--model", default="mlx-community/all-MiniLM-L6-v2-4bit")
    tune.add_argument("--seed", type=int, default=0)
    tune.add_argument("--run", action="store_true", help="run the training command instead of only printing it")
    return parser


def _search(args: argparse.Namespace) -> int:
    for hit in _bible(args).search(args.query, args.k, args.mode):
        print(f"{hit.score:.3f}  {hit.name} · {hit.section}: {hit.text}")
    return 0


def _similar(args: argparse.Namespace) -> int:
    for item in _bible(args).similar(args.path, args.k):
        print(f"{item.score:.3f}  {item.name}  ({item.path})")
    return 0


def _sync(args: argparse.Namespace) -> int:
    report = _synced(args)[1]
    print(f"added {len(report.added)}, changed {len(report.changed)}, removed {len(report.removed)}")
    return 0


COMMANDS: dict[str, Command] = {
    "app": _app,
    "ask": _ask,
    "check": _check,
    "demo": _demo,
    "eval": _eval,
    "finetune": _finetune,
    "map": _map,
    "search": _search,
    "similar": _similar,
    "sync": _sync,
}
