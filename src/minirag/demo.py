"""Provide a small invented cast and a golden set of questions about it, so everything can be tried at once.

Two contradictions are planted on purpose, for the consistency check to find: Ada is said to live alone
and never leave the island but also to visit the village market, and Marek is said to have no friends
while Ines calls him her closest friend.
"""

from typing import TYPE_CHECKING

from minirag.metrics import Benchmark
from minirag.metrics import Query
from minirag.vault import Character
from minirag.vault import render

if TYPE_CHECKING:
    from pathlib import Path

type Entry = tuple[str, str, dict[str, str]]

CAST: dict[str, Entry] = {
    "ada-vale.md": (
        "Ada Vale",
        "protagonist",
        {
            "Goal": "Keep the lighthouse burning every night, whatever the weather.",
            "Motivation": "Her younger brother drowned on a stormy night when the light failed. She blames herself.",
            "Conflict": "The harbour board wants to replace her with an automatic lamp. She fears the sea and the village.",
            "Arc": "She learns to forgive the sea and to leave the island.",
            "Notes": "Ada lives alone and never leaves the island. Every Sunday she walks to the village market.",
        },
    ),
    "marek-holt.md": (
        "Marek Holt",
        "antagonist",
        {
            "Goal": "Automate the lighthouse so the land can be sold to a shipping company.",
            "Motivation": "He grew up poor and is determined never to be poor again. He takes bribes from smugglers.",
            "Conflict": "Ada refuses to leave, and a journalist is asking questions about the harbour accounts.",
            "Notes": "Marek has no friends and trusts no one.",
        },
    ),
    "ines-calloway.md": (
        "Ines Calloway",
        "ally",
        {
            "Goal": "Open a clinic in the village for the families who cannot pay.",
            "Motivation": "A former army surgeon, haunted by a battlefield mistake that cost a young soldier his life.",
            "Notes": "Her closest friend is Marek Holt, who once paid for her medical books.",
        },
    ),
    "tobias-wren.md": (
        "Tobias Wren",
        "catalyst",
        {
            "Goal": "Find his mother, who left the port town when he was three.",
            "Motivation": "A twelve-year-old orphan and pickpocket who stowed away on a cargo ship.",
            "Conflict": "Ada takes him in, but he keeps stealing from her.",
        },
    ),
    "noor-farouk.md": (
        "Captain Noor Farouk",
        "foil",
        {
            "Goal": "One last smuggling voyage to clear her debts.",
            "Motivation": "She owes a dangerous lender far more money than the ship is worth.",
            "Conflict": "Marek controls the harbour fees, and she cannot sail without paying him.",
        },
    ),
    "father-anselm.md": (
        "Father Anselm",
        "mentor",
        {
            "Goal": "Keep the village together through the hard winter.",
            "Motivation": "He lost his faith years ago and hides it from his congregation.",
            "Epiphany": "He realizes that caring for people matters more than believing.",
        },
    ),
    "lysa-brandt.md": (
        "Lysa Brandt",
        "investigator",
        {
            "Goal": "Write an exposé on corruption at the harbour and make her name.",
            "Motivation": "A reporter from the city who was passed over for a promotion.",
            "Conflict": "No one in the village will talk to an outsider.",
        },
    ),
    "old-bram.md": (
        "Old Bram",
        "keeper of secrets",
        {
            "Goal": "Tell the truth about the night of the storm before he dies.",
            "Motivation": "An elderly retired fisherman and storyteller. He saw what really happened the night Ada's brother drowned.",
            "Conflict": "The truth would shame the harbour board.",
        },
    ),
}

QUESTIONS: tuple[tuple[str, str, dict[str, int]], ...] = (
    ("q01", "who feels guilty about a drowned sibling", {"ada-vale.md": 1}),
    ("q02", "character secretly doubting their religion", {"father-anselm.md": 1}),
    ("q03", "who takes bribes", {"marek-holt.md": 1}),
    ("q04", "an orphan looking for their mother", {"tobias-wren.md": 1}),
    ("q05", "a doctor haunted by a mistake in war", {"ines-calloway.md": 1}),
    ("q06", "who is deep in debt", {"noor-farouk.md": 1}),
    ("q07", "reporter investigating corruption", {"lysa-brandt.md": 2, "marek-holt.md": 1}),
    ("q08", "who knows the truth about the night of the storm", {"old-bram.md": 2, "ada-vale.md": 1}),
    ("q09", "who wants to automate the lighthouse", {"marek-holt.md": 2, "ada-vale.md": 1}),
    ("q10", "smuggling", {"noor-farouk.md": 2, "marek-holt.md": 1}),
    ("q11", "elderly storyteller", {"old-bram.md": 1}),
    ("q12", "a young thief", {"tobias-wren.md": 1}),
    ("q13", "who is afraid of the sea", {"ada-vale.md": 1}),
    ("q14", "someone who lost faith but hides it", {"father-anselm.md": 1}),
)


def benchmark() -> Benchmark:
    """Return the golden set for the demo cast.

    :return: fourteen queries, some worded like the text and some only meaning the same.
    """
    return Benchmark(tuple(Query(i, text, dict(rel)) for i, text, rel in QUESTIONS))


def write_demo(folder: Path) -> list[Path]:
    """Write the demo cast as Markdown files, and the golden set as ``benchmark.jsonl``.

    :param folder: where to write; created if missing.
    :return: the files written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for path, (name, role, sections) in CAST.items():
        character = Character(path, f"demo-{path.removesuffix('.md')}", name, role, sections=dict(sections))
        target = folder / path
        target.write_text(render(character), encoding="utf-8")
        written.append(target)
    benchmark().save(folder / "benchmark.jsonl")
    return [*written, folder / "benchmark.jsonl"]
