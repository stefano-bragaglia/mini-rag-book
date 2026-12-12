[🏠 Contents](index.md) · [← Previous: Chapter 10 — The RAG Pipeline](10-rag-pipeline.md)

# Chapter 11 — Measuring RAG

Retrieval metrics (Chapter 5) say whether the right passages were found. They say nothing about whether the *answer* is good. RAG evaluation adds three questions ([Es 2023](references.md#es2023)):

| Question | Metric | How it is computed here |
|---|---|---|
| Does the answer stick to the sources? | **Faithfulness** | a judge model lists the answer's claims and says whether the sources support each |
| Are the cited sources real? | **Citation validity** | share of `[n]` that point at a shown passage (no model needed) |
| Does the answer address the question? | **Answer relevance** | cosine between question and answer embeddings (a cheap proxy) |
| Does it admit ignorance? | **Abstention** | whether the answer is the "I don't know" sentence |

## 11.1 Citation validity and relevance

These two need no language model:

```python
# src/minirag/ragmetrics.py (citation_validity)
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
```

```python
# src/minirag/ragmetrics.py (answer_relevance)
def answer_relevance(embedder: Embedder, question: str, answer: str) -> float:
    """Return how close, in embedding space, an answer is to the question.

    A cheap proxy: an off-topic answer scores low. It cannot tell a right answer from a wrong one.

    :param embedder: the embedder to measure with.
    :param question: the question.
    :param answer: the answer text.
    :return: a cosine similarity.
    """
    return cosine(embedder.embed_queries([question])[0], embedder.embed_documents([answer])[0])
```

Relevance is a *proxy*: an off-topic answer scores low, but a fluent wrong answer about the right subject scores high. Treat a low value as a flag to look, and a high value as no proof.

## 11.2 Faithfulness by a judge model

For faithfulness, a second model call asks: "list the claims in this answer and say, for each, whether the sources support it." This is the **LLM-as-judge** technique ([Zheng 2023](references.md#zheng2023)), which tracks human judgement well for strong judges, with known biases (favouring longer answers, favouring its own style) that a *small local judge* will have more of. Use it to *rank configurations against each other*, not as an absolute truth.

```python
# src/minirag/ragmetrics.py (faithfulness)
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
```

The judge's reply is parsed leniently, because small models add prose around the JSON:

```python
# src/minirag/rag.py (extract_json)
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
```

```pycon
>>> from minirag.rag import RagPipeline, Passage, Answer
>>> from minirag.llm import ScriptedChat
>>> from minirag.embedders import HashingEmbedder
>>> from minirag.ragmetrics import faithfulness, score_answer
>>> passages = (Passage("ada", "Ada", "Ada keeps the lighthouse."),)
>>> answer = Answer("Ada keeps the lighthouse [1] and is rich.", passages, (1,), ())
>>> judge = ScriptedChat(['Here is my verdict: {"claims": [{"claim": "Ada keeps the lighthouse", "supported": true}, {"claim": "Ada is rich", "supported": false}]}'])
>>> faithfulness(judge, answer)
0.5
>>> judge = ScriptedChat(['{"claims": [{"claim": "Ada keeps the lighthouse", "supported": true}]}'])
>>> score_answer(HashingEmbedder(), "Who keeps the lighthouse?", answer, judge)
RagScores(faithfulness=1.0, citation_validity=1.0, relevance=0.48795003647426655, abstained=False)
```

The first judge found two claims and one supported: faithfulness 0.5. The scripted reply is wrapped in prose on purpose; the parser still finds the JSON.

## 11.3 A RAG test set

A RAG benchmark is a list of questions, ideally with the expected answer and the passages that contain it, run through the pipeline; the scores above are averaged. Start with the retrieval golden set of Chapter 5 (it already says which characters hold the answer) and add three kinds of question:

* **Answerable** questions (the common case);
* **Unanswerable** ones ("What is Ada's favourite colour?" when no file says): the right behaviour is to abstain;
* **Trap** questions, whose wrong answer is in the sources of a *different* character.

`minirag eval` measures retrieval on the demo set; running the RAG metrics over a question list with a live model is the exercise at the end of the chapter, because it needs the model that the author's machine has and this book's sandbox did not.

## 11.4 Reading the results

* **Low retrieval recall → low everything.** Fix retrieval first.
* **High recall, low faithfulness** → the prompt or the model: tighten the instructions, lower the temperature, reduce `k`.
* **High faithfulness, many abstentions on answerable questions** → the model is too timid or the passages too fragmentary: try larger chunks with context.
* **Citation validity below 1** → the model is inventing sources. A hard failure for a feature that promises citations.

## Questions and exercises

1. A model answers "I don't know" to an answerable question. Which metrics notice? Which do not?
2. Why should the judge be a *different* model from the one that wrote the answer, when possible?
3. What does `faithfulness` return for an answer with no claims, and why is `None` better than 1.0?
4. *Extend:* write `abstention_rate(answers)` and a test with one answerable and one unanswerable question.
5. *Measure it:* write 5 answerable and 5 unanswerable questions for the demo cast. With a real local model, compute the table for `k=3` and `k=6`.
6. *Research:* read the abstract of the RAGAS paper ([Es 2023](references.md#es2023)). Which of its metrics need no reference answer, and why does that matter?

Answers: [Appendix C, Chapter 11](appendix-c-answers.md#chapter-11).

---

[🏠 Contents](index.md) · [Next: Chapter 12 — Tuning and Fine-Tuning →](12-tuning.md)
