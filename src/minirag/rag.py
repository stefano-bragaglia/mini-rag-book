"""Answer questions from retrieved passages, and say which passages the answer rests on."""

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Protocol

from minirag.llm import LlmError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.llm import ChatModel
    from minirag.llm import Message

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided. "
    "Cite the sources you use as [1], [2], and so on, right after the claim they support. "
    "If the sources do not contain the answer, reply exactly: I don't know based on the sources."
)
NO_ANSWER = "I don't know based on the sources."
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Passage:
    """Hold a retrievable piece of text.

    :param id: a stable identifier.
    :param title: a short label shown in citations.
    :param text: the passage itself.
    :param score: how well the retriever matched it to the question; ``None`` if unknown.
    """

    id: str
    title: str
    text: str
    score: float | None = None


class Retriever(Protocol):
    """Describe anything that finds passages for a question."""

    def retrieve(self, query: str, k: int) -> list[Passage]:
        """Return the ``k`` most relevant passages.

        :param query: the question.
        :param k: how many passages to return.
        :return: the passages, most relevant first.
        """
        ...


@dataclass(frozen=True)
class Answer:
    """Hold an answer with its evidence.

    :param text: what the model said.
    :param passages: the passages it was shown, in citation order ([1] is the first).
    :param cited: the numbers (starting at 1) of the passages the answer cites, in order of first mention.
    :param invalid: citation numbers that point at no passage: a sign of hallucination.
    """

    text: str
    passages: tuple[Passage, ...]
    cited: tuple[int, ...]
    invalid: tuple[int, ...]

    @property
    def cited_passages(self) -> list[Passage]:
        """Return the passages the answer actually cites.

        :return: the cited passages, in citation order.
        """
        return [self.passages[n - 1] for n in self.cited]


def build_messages(question: str, passages: Sequence[Passage]) -> list[Message]:
    """Build the prompt: instructions, the numbered sources, then the question.

    >>> msgs = build_messages("Who?", [Passage("a", "Ada", "Ada is a pilot.")])
    >>> "[1] Ada" in msgs[1]["content"]
    True

    :param question: the user's question.
    :param passages: the retrieved passages.
    :return: a system message and a user message.
    """
    sources = "\n\n".join(f"[{n}] {p.title}\n{p.text}" for n, p in enumerate(passages, start=1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
    ]


def parse_citations(text: str, count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Find the ``[n]`` citations in a text, and split them into valid and invalid.

    >>> parse_citations("A [2]. B [1][2]. C [9].", count=3)
    ((2, 1), (9,))

    :param text: the model's answer.
    :param count: how many passages were shown.
    :return: the valid numbers and the invalid numbers, each in order of first mention without repeats.
    """
    seen = dict.fromkeys(int(n) for n in _CITATION.findall(text))
    return tuple(n for n in seen if 1 <= n <= count), tuple(n for n in seen if not 1 <= n <= count)


class RagPipeline:
    """Retrieve, then generate: the whole of RAG in one small class.

    :param retriever: where passages come from.
    :param llm: the model that writes the answer.
    :param k: how many passages to show the model; 5 by default.
    """

    def __init__(self, retriever: Retriever, llm: ChatModel, k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def answer(self, question: str) -> Answer:
        """Answer a question from the retrieved passages.

        With no passages the model is not called at all: there is nothing to rest an answer on.

        :param question: the user's question.
        :return: the answer with its citations.
        :raises LlmError: if the model fails.
        """
        passages = tuple(self.retriever.retrieve(question, self.k))
        if not passages:
            return Answer(NO_ANSWER, (), (), ())
        text = self.llm.complete(build_messages(question, passages)).strip()
        cited, invalid = parse_citations(text, len(passages))
        return Answer(text, passages, cited, invalid)


def extract_json(text: str) -> object:
    r"""Pull the first JSON object out of a model's reply, which may wrap it in prose or code fences.

    The object may be followed by more text, even by more braces, and the first ``{`` may not start the object
    (a note such as ``{see below}`` can come first).

    >>> extract_json('Sure! ```json\\n{"ok": true}\\n``` Done.')
    {'ok': True}
    >>> extract_json('{"a": 1}\\n\\nNote: {"a": 1} is the only issue.')
    {'a': 1}

    :param text: the reply.
    :return: the decoded value.
    :raises LlmError: if no valid JSON object is found.
    """
    decoder = json.JSONDecoder()
    error: ValueError | None = None
    for start in (i for i, char in enumerate(text) if char == "{"):
        try:
            return decoder.raw_decode(text, start)[0]
        except ValueError as problem:
            error = error or problem
    if error is None:
        raise LlmError(f"no JSON object in the reply, which began: {text[:120]!r}")
    raise LlmError(f"invalid JSON in the reply: {error}; it began: {text[:120]!r}") from error
