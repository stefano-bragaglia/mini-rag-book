[🏠 Contents](index.md) · [← Previous: Chapter 9 — Local Language Models](09-local-llms.md)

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

```python
# src/minirag/rag.py (RagPipeline)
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
```

## 10.2 The prompt

The prompt does three jobs: restrict the model to the sources, number them so claims can cite `[1]`, `[2]`, and define a way out when the sources are silent.

```python
# src/minirag/rag.py (build_messages)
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
```

```pycon
>>> from minirag.rag import Passage, build_messages
>>> messages = build_messages("Who keeps the lighthouse?", [Passage("ada.md#0", "Ada", "Ada keeps the lighthouse."), Passage("marek.md#2", "Marek", "Marek smuggles tea.")])
>>> print(messages[1]["content"])
Sources:
<BLANKLINE>
[1] Ada
Ada keeps the lighthouse.
<BLANKLINE>
[2] Marek
Marek smuggles tea.
<BLANKLINE>
Question: Who keeps the lighthouse?
```

## 10.3 Citations

If the model writes `[1]` or `[3]`, we can look the numbers up. `parse_citations` splits them into **valid** (a passage with that number was shown) and **invalid** (the model invented a source, a clear sign of hallucination):

```python
# src/minirag/rag.py (parse_citations)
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
```

```pycon
>>> from minirag.rag import parse_citations
>>> parse_citations("Ada keeps it [1]. Marek smuggles [2][1]. Someone else [7].", count=2)
((1, 2), (7,))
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
('Ada keeps the lighthouse [1].', (1,), ())
>>> [p.title for p in answer.cited_passages]
['Ada']
```

If the retriever finds nothing the model is **not called**: asking a model to answer from no sources only invites invention.

```pycon
>>> class Empty:
...     def retrieve(self, query, k):
...         return []
>>> RagPipeline(Empty(), ScriptedChat([])).answer("anything?").text
"I don't know based on the sources."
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

---

[🏠 Contents](index.md) · [Next: Chapter 11 — Measuring RAG →](11-measuring-rag.md)
