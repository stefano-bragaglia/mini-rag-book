"""Measure a RAG answer for grounding, real citations and relevance to the question."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from minirag.rag import NO_ANSWER
from minirag.rag import extract_json
from minirag.vectors import cosine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from minirag.embedders import Embedder
    from minirag.llm import ChatModel
    from minirag.llm import Message
    from minirag.rag import Answer

JUDGE_PROMPT = (
    "You check an answer against numbered sources. List every factual claim in the answer, and for each say "
    'whether the sources support it. Reply with JSON only: {"claims": [{"claim": "...", "supported": true}]}.'
)


@dataclass(frozen=True)
class RagScores:
    """Hold the quality scores of one answer.

    :param faithfulness: the share of the answer's claims that the sources support; ``None`` if it made no claims.
    :param citation_validity: the share of citations that point at a real passage; ``None`` if there are none.
    :param relevance: the cosine similarity between question and answer.
    :param abstained: whether the model said it did not know.
    """

    faithfulness: float | None
    citation_validity: float | None
    relevance: float
    abstained: bool


def answer_relevance(embedder: Embedder, question: str, answer: str) -> float:
    """Return how close, in embedding space, an answer is to the question.

    A cheap proxy: an off-topic answer scores low. It cannot tell a right answer from a wrong one.

    :param embedder: the embedder to measure with.
    :param question: the question.
    :param answer: the answer text.
    :return: a cosine similarity.
    """
    return cosine(embedder.embed_queries([question])[0], embedder.embed_documents([answer])[0])


def citation_validity(answer: Answer) -> float | None:
    """Return the share of citations that refer to a passage that exists.

    >>> from minirag.rag import Answer, Passage
    >>> citation_validity(Answer("x [1] [5]", (Passage("a", "A", "t"),), (1,), (5,)))
    0.5

    :param answer: the answer.
    :return: a number between 0 and 1, or ``None`` if the answer cites nothing.
    """
    total = len(answer.cited) + len(answer.invalid)
    return len(answer.cited) / total if total else None


def faithfulness(judge: ChatModel, answer: Answer) -> float | None:
    """Ask a language model to check every claim of the answer against its sources ("LLM as a judge").

    :param judge: the model that judges; ideally not the one that answered.
    :param answer: the answer under test.
    :return: the share of supported claims, or ``None`` if the answer is an abstention or has no claims.
    :raises LlmError: if the judge's reply cannot be understood.
    """
    if answer.text == NO_ANSWER or not answer.passages:
        return None
    sources = "\n\n".join(f"[{n}] {p.text}" for n, p in enumerate(answer.passages, start=1))
    messages: list[Message] = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"Sources:\n{sources}\n\nAnswer:\n{answer.text}"},
    ]
    verdicts = _verdicts(extract_json(judge.complete(messages, max_tokens=1024)))
    return sum(verdicts) / len(verdicts) if verdicts else None


def score_answer(embedder: Embedder, question: str, answer: Answer, judge: ChatModel | None = None) -> RagScores:
    """Compute every RAG score for one answer.

    :param embedder: used for relevance.
    :param question: the question.
    :param answer: the answer.
    :param judge: the model for faithfulness; ``None`` skips that score.
    :return: the scores.
    :raises LlmError: if the judge's reply cannot be understood.
    """
    return RagScores(
        faithfulness=faithfulness(judge, answer) if judge else None,
        citation_validity=citation_validity(answer),
        relevance=answer_relevance(embedder, question, answer.text),
        abstained=answer.text == NO_ANSWER,
    )


def _verdicts(data: object) -> list[bool]:
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(claims, list):
        return []
    return [bool(c.get("supported")) for c in claims if isinstance(c, dict)]


def format_scores(scores: Sequence[RagScores]) -> str:
    """Summarize many answers' scores as one line of means.

    :param scores: the scores of several answers.
    :return: text such as ``faithfulness=0.90 citations=1.00 relevance=0.42 abstained=1/10``.
    """

    def mean(values: list[float]) -> str:
        return f"{sum(values) / len(values):.2f}" if values else "n/a"

    faith = [s.faithfulness for s in scores if s.faithfulness is not None]
    cites = [s.citation_validity for s in scores if s.citation_validity is not None]
    abstained = sum(s.abstained for s in scores)
    return (
        f"faithfulness={mean(faith)} citations={mean(cites)} "
        f"relevance={mean([s.relevance for s in scores])} abstained={abstained}/{len(scores)}"
    )


__all__ = [
    "JUDGE_PROMPT",
    "RagScores",
    "answer_relevance",
    "citation_validity",
    "faithfulness",
    "format_scores",
    "score_answer",
]
