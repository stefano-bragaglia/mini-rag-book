# Chapter 10 — The RAG Pipeline

**Retrieval-augmented generation (RAG)** ([Lewis 2020](references.md#lewis2020)) answers a question by first *retrieving* relevant passages from your own data and then asking a language model to answer *from those passages*. It is the way to make a model talk about text it was never trained on (your manuscript) and to keep it honest (it must point at its sources).

## 10.1 The shape of RAG

```mermaid
flowchart LR
    Q[Question] --> R[Retriever: hybrid search]
    R --> P[Top k passages]
    P --> B[Prompt: numbered sources + question]
    Q --> B
    B --> L[Local LLM]
    L --> A[Answer with citations 1 2]
    A --> C[Check citations]
```

The whole pipeline is one small class. It depends on two protocols, so any retriever and any model fit:

{{code:src/minirag/rag.py::RagPipeline}}

## 10.2 The prompt

The prompt does three jobs: restrict the model to the sources, number them so claims can cite `[1]`, `[2]`, and define a way out when the sources are silent.

{{code:src/minirag/rag.py::build_messages}}

```pycon
>>> from minirag.rag import Passage, build_messages
>>> messages = build_messages("Who keeps the lighthouse?", [Passage("ada.md#0", "Ada", "Ada keeps the lighthouse."), Passage("marek.md#2", "Marek", "Marek smuggles tea.")])
>>> print(messages[1]["content"])
```

## 10.3 Citations

If the model writes `[1]` or `[3]`, we can look the numbers up. `parse_citations` splits them into **valid** (a passage with that number was shown) and **invalid** (the model invented a source, a clear sign of hallucination):

{{code:src/minirag/rag.py::parse_citations}}

```pycon
>>> from minirag.rag import parse_citations
>>> parse_citations("Ada keeps it [1]. Marek smuggles [2][1]. Someone else [7].", count=2)
```

## 10.4 Running it

With a scripted model standing in for the real one, the entire pipeline runs and can be inspected:

```pycon
>>> from minirag.rag import RagPipeline, Passage
>>> from minirag.llm import ScriptedChat
>>> class Fixed:
...     def retrieve(self, query, k):
...         return [Passage("ada", "Ada", "Ada keeps the lighthouse and never leaves the island.")]
>>> pipeline = RagPipeline(Fixed(), ScriptedChat(["Ada keeps the lighthouse [1]."]))
>>> answer = pipeline.answer("Who keeps the lighthouse?")
>>> answer.text, answer.cited, answer.invalid
>>> [p.title for p in answer.cited_passages]
```

If the retriever finds nothing the model is **not called**: asking a model to answer from no sources only invites invention.

```pycon
>>> class Empty:
...     def retrieve(self, query, k):
...         return []
>>> RagPipeline(Empty(), ScriptedChat([])).answer("anything?").text
```

With a real model, one command does it all (after `uv run mlx_lm.server ...`, [Chapter 9](09-local-llms.md)):

```text
$ uv run minirag ask ./cast "Who is afraid of the sea?" --embedder mlx
```

## 10.5 What goes wrong

RAG fails in four places, and the next chapter measures each:

1. **Retrieval misses the passage** (the metrics of [Chapter 5](05-measuring-retrieval.md)).
2. **Retrieval finds it, the model ignores it** and answers from memory.
3. **The model uses the passage but adds claims the passage does not support.**
4. **The model answers when it should say it does not know.**

## Questions and exercises

1. Why is the "I don't know" instruction part of the *system* prompt, and why is the pipeline's no-passages shortcut also needed?
2. A model cites `[3]` when only two passages were shown. What does `Answer.invalid` hold, and what should an interface do?
3. Why number the passages instead of naming the characters in the citation?
4. *Extend:* add a `max_context_words` budget to `RagPipeline` that drops the lowest-ranked passages until the prompt fits.
5. *Measure it:* with a real model, ask 10 questions twice, once with `k=2` and once with `k=8`. Where do answers get worse as `k` grows? (This is the "lost in the middle" effect.)
6. *Research:* read the abstract of the original RAG paper ([Lewis 2020](references.md#lewis2020)). How do its retriever and generator differ from the pipeline built here?

Answers: [Appendix C, Chapter 10](appendix-c-answers.md#chapter-10).
