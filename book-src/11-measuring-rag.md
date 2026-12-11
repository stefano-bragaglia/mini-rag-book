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

{{code:src/minirag/ragmetrics.py::citation_validity}}

{{code:src/minirag/ragmetrics.py::answer_relevance}}

Relevance is a *proxy*: an off-topic answer scores low, but a fluent wrong answer about the right subject scores high. Treat a low value as a flag to look, and a high value as no proof.

## 11.2 Faithfulness by a judge model

For faithfulness, a second model call asks: "list the claims in this answer and say, for each, whether the sources support it." This is the **LLM-as-judge** technique ([Zheng 2023](references.md#zheng2023)), which tracks human judgement well for strong judges, with known biases (favouring longer answers, favouring its own style) that a *small local judge* will have more of. Use it to *rank configurations against each other*, not as an absolute truth.

{{code:src/minirag/ragmetrics.py::faithfulness}}

The judge's reply is parsed leniently, because small models add prose around the JSON:

{{code:src/minirag/rag.py::extract_json}}

```pycon
>>> from minirag.rag import RagPipeline, Passage, Answer
>>> from minirag.llm import ScriptedChat
>>> from minirag.embedders import HashingEmbedder
>>> from minirag.ragmetrics import faithfulness, score_answer
>>> passages = (Passage("ada", "Ada", "Ada keeps the lighthouse."),)
>>> answer = Answer("Ada keeps the lighthouse [1] and is rich.", passages, (1,), ())
>>> judge = ScriptedChat(['Here is my verdict: {"claims": [{"claim": "Ada keeps the lighthouse", "supported": true}, {"claim": "Ada is rich", "supported": false}]}'])
>>> faithfulness(judge, answer)
>>> judge = ScriptedChat(['{"claims": [{"claim": "Ada keeps the lighthouse", "supported": true}]}'])
>>> score_answer(HashingEmbedder(), "Who keeps the lighthouse?", answer, judge)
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
