"""Check a cast for contradictions with a language model: within one character, and between characters."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.rag import extract_json

if TYPE_CHECKING:
    from minirag.bible import CharacterBible
    from minirag.llm import ChatModel
    from minirag.llm import Message
    from minirag.vault import Character

REPLY_FORMAT = (
    'Reply with JSON only: {"issues": [{"description": "...", "quotes": ["exact words from the text", "..."]}]}. '
    'If there is no contradiction reply {"issues": []}. Report only real contradictions, not missing information. '
    "A goal, an arc or an epiphany describes how the character changes during the story: it never contradicts "
    "how the character starts out."
)
ONE_PROMPT = (
    "You proofread a character bible for a novel. Find statements about the character that contradict each other. "
)
PAIR_PROMPT = (
    "You proofread a character bible for a novel. Find statements in the two entries that contradict each other "
    "(for example about their relationship, history or traits). "
)


@dataclass(frozen=True)
class Issue:
    """Hold one contradiction.

    :param characters: the files involved: one for a self-contradiction, two for a clash between characters.
    :param description: what clashes with what.
    :param quotes: the words in the text that clash.
    """

    characters: tuple[str, ...]
    description: str
    quotes: tuple[str, ...]


def check_all(llm: ChatModel, bible: CharacterBible) -> list[Issue]:
    """Run both checks over the whole cast.

    :param llm: the model that proofreads.
    :param bible: the cast.
    :return: every issue found.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    issues: list[Issue] = []
    for path in bible.names:
        issues += check_character(llm, bible.character(path))
    for a, b in related_pairs(bible):
        issues += check_pair(llm, bible.character(a), bible.character(b))
    return _distinct(issues)


def check_character(llm: ChatModel, character: Character) -> list[Issue]:
    """Look for statements within one character that contradict each other.

    :param llm: the model that proofreads.
    :param character: the character.
    :return: the issues found.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    messages: list[Message] = [
        {"role": "system", "content": ONE_PROMPT + REPLY_FORMAT},
        {"role": "user", "content": f"# {character.name}\n\n{character.text}"},
    ]
    return _issues(llm, messages, (character.path,))


def check_pair(llm: ChatModel, first: Character, second: Character) -> list[Issue]:
    """Look for statements in two characters that contradict each other.

    :param llm: the model that proofreads.
    :param first: one character.
    :param second: the other.
    :return: the issues found, without those whose quotes come from one character only; a contradiction inside one of them is the
        job of :func:`check_character`.
    :raises LlmError: if the model fails or answers in an unusable format.
    """
    entries = f"# {first.name}\n\n{first.text}\n\n# {second.name}\n\n{second.text}"
    messages: list[Message] = [
        {"role": "system", "content": PAIR_PROMPT + REPLY_FORMAT},
        {"role": "user", "content": entries},
    ]
    found = _issues(llm, messages, (first.path, second.path))
    return [i for i in found if not i.quotes or (_quotes_in(i, first.text) and _quotes_in(i, second.text))]


def related_pairs(bible: CharacterBible) -> list[tuple[str, str]]:
    """Find the pairs of characters where one's file mentions the other by name.

    Checking every pair would grow with the square of the cast; characters who never mention each
    other rarely contradict each other, so a name mention is a cheap filter.

    :param bible: the cast.
    :return: each related pair once, in file order.
    """
    texts = {path: bible.character(path).text for path in bible.names}
    pairs: list[tuple[str, str]] = []
    paths = list(texts)
    for i, a in enumerate(paths):
        for b in paths[i + 1 :]:
            if _mentions(texts[a], bible.names[b]) or _mentions(texts[b], bible.names[a]):
                pairs.append((a, b))  # noqa: PERF401 - the condition spans two directions
    return pairs


def _distinct(issues: list[Issue]) -> list[Issue]:
    """Drop issues that quote the same words as an earlier one."""
    seen: set[frozenset[str]] = set()
    kept: list[Issue] = []
    for issue in issues:
        key = frozenset(_plain(q) for q in issue.quotes)
        if key and key in seen:
            continue
        seen.add(key)
        kept.append(issue)
    return kept


def _plain(text: str) -> str:
    """Lower-case ``text`` without a leading ``Section:`` label and without surrounding punctuation."""
    return " ".join(re.sub(r"^\s*\w+:\s+", "", text).lower().split()).strip(" .\"'")


def _quotes_in(issue: Issue, text: str) -> bool:
    """Tell whether at least one of the issue's quotes appears in ``text``."""
    plain = _plain(text)
    return any(_plain(q) and _plain(q) in plain for q in issue.quotes)


def _issues(llm: ChatModel, messages: list[Message], paths: tuple[str, ...]) -> list[Issue]:
    data = extract_json(llm.complete(messages, max_tokens=1024))
    found = data.get("issues") if isinstance(data, dict) else None
    if not isinstance(found, list):
        return []
    return [
        Issue(paths, str(item.get("description", "")), tuple(str(q) for q in item.get("quotes", [])))
        for item in found
        if isinstance(item, dict) and item.get("description")
    ]


def _mentions(text: str, name: str) -> bool:
    """Tell whether ``text`` mentions ``name`` in full, or by its first or last word."""
    words = [name, *name.split()]
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words if len(w) > 2)
