[🏠 Contents](index.md) · [← Previous: Chapter 8 — Chunking and Hybrid Search](08-chunking-and-hybrid-search.md)

# Chapter 9 — Local Language Models

Retrieval finds passages. To turn them into an *answer* we need a language model. This chapter connects the project to one that runs on your own machine, and does so behind a small interface so that testing, and a future hosted model, need no changes elsewhere.

## 9.1 Running a model with mlx-lm

`mlx-lm` is Apple's package for running and fine-tuning language models with MLX. It downloads a quantized model from the Hugging Face Hub the first time and runs it on the GPU. It can serve the model over HTTP in the *OpenAI chat-completions format*, which many tools speak:

```text
$ uv sync
$ uv run mlx_lm.server --model mlx-community/Qwen3-4B-4bit
```

The server listens on `127.0.0.1:8080` by default. A 4B-parameter model, 4-bit quantized, takes a few GB of memory and answers in seconds on an M4 with 32 GB; `mlx-community/Qwen3-0.6B-4bit` is a smaller choice for trying things out. Check each model's page on the Hub for its licence and its chat format.

> **Box — why a server, not a library call?** Running the model in its own process keeps the application small, keeps the model loaded between questions, and lets you swap the model by restarting a command. The application only needs an HTTP client, which the standard library provides.

## 9.2 The interface

The code needs one capability: *given chat messages, return the reply*.

```python
# src/minirag/llm.py (ChatModel)
class ChatModel(Protocol):
    """Describe anything that can answer a chat: a local server, a remote API, or a test double."""

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return the model's reply to a conversation.

        :param messages: the conversation so far.
        :param temperature: 0 for the most predictable answer; higher for more varied ones.
        :param max_tokens: the longest reply to allow.
        :return: the reply text.
        :raises LlmError: if the model could not answer.
        """
        ...
```

Three implementations:

* `OpenAiChat`, a client built on `urllib` (no dependency), which works with `mlx_lm.server` and with anything else that speaks the same protocol.
* `ScriptedChat`, a fake that returns canned replies: the whole RAG and evaluation machinery can be *tested* without a model.
* *A future hosted API class*, a few lines more, if you ever want one.

```python
# src/minirag/llm.py (OpenAiChat)
class OpenAiChat:
    """Call ``POST {base_url}/chat/completions``, using only the standard library.

    Start a local model with, for example, ``mlx_lm.server --model mlx-community/Qwen3-4B-4bit``
    (it listens on port 8080 by default), then use the defaults.

    :param base_url: the API root; ``http://127.0.0.1:8080/v1`` by default.
    :param model: the model name to send; ``default_model`` makes mlx_lm.server use the model it was started with.
    :param api_key: a bearer token, if the server wants one; ``None`` by default.
    :param timeout: seconds to wait for a reply; 300 by default, because local models can be slow.
    :param thinking_tokens: tokens added to every request's limit, for models that *think* before they answer: the
        reasoning counts against the limit, and a model that runs out while thinking sends no answer at all.
    :param think: whether to let a model that can think do so. ``False`` (the default) sends
        ``chat_template_kwargs={"enable_thinking": false}``, which ``mlx_lm.server`` hands to the model's chat
        template; a template without that switch ignores it.
    :raises ValueError: if ``base_url`` is not an http or https URL.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "default_model",
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
        thinking_tokens: int = 4096,
        think: bool = False,
    ) -> None:
        if urllib.parse.urlparse(base_url).scheme not in {"http", "https"}:
            raise ValueError("base_url must be an http or https URL")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.thinking_tokens = thinking_tokens
        self.think = think

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return the model's reply; see :class:`ChatModel`.

        :param messages: the conversation so far.
        :param temperature: the sampling temperature.
        :param max_tokens: the longest reply to allow.
        :return: the reply text.
        :raises LlmError: if the server is unreachable, answers with an error, or answers in an unexpected shape.
        """
        body: dict[str, object] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens + self.thinking_tokens,
            "chat_template_kwargs": {"enable_thinking": self.think},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(  # noqa: S310 - the scheme is checked in __init__
            f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                data = json.load(response)
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise LlmError(f"cannot reach {self.base_url}: {error}") from error
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LlmError(f"unexpected reply from {self.base_url}: {error}") from error
        if not content:
            raise LlmError(
                f"the model sent no answer (finish_reason={choice.get('finish_reason')}): it probably spent its "
                f"{body['max_tokens']} tokens thinking; raise --llm-thinking-tokens, or use a model that does not think"
            )
        return str(content)
```

Errors are turned into one exception, `LlmError`, with a message for the human. With no server running:

```pycon
>>> from minirag.llm import OpenAiChat, LlmError, ScriptedChat
>>> chat = OpenAiChat("http://127.0.0.1:9/v1", model="none", timeout=2)
>>> try:
...     chat.complete([{"role": "user", "content": "hi"}])
... except LlmError as error:
...     print("LlmError:", str(error)[:48])
LlmError: cannot reach http://127.0.0.1:9/v1: <urlopen err
>>> ScriptedChat(["hello"]).complete([{"role": "user", "content": "hi"}])
'hello'
```

### Models that think

Some models (Gemma 4 is one) *think* before they answer: they write their reasoning first, and the server reports it in a separate `reasoning` field. The reasoning counts against `max_tokens`. A request that allows 512 tokens can be used up entirely by the thinking, and then the server sends `content: null`, an answer with no text. An earlier version of this client turned that into the string `"None"`, which is the worst way to fail: it looks like an answer. Now the client does three things. It tells the model not to think (`chat_template_kwargs={"enable_thinking": false}`, which `mlx_lm.server` passes to the chat template; `--llm-think` turns thinking back on). It adds a `thinking_tokens` allowance (4096 by default, `--llm-thinking-tokens` on the command line) to every limit, and when a reply still has no text it raises an `LlmError` that says so, with the server's `finish_reason`.

## 9.3 Prompting for a small model

Small local models follow short, explicit instructions best. Three habits used in the next chapter:

1. **Say what to do when you do not know.** Without it a model improvises.
2. **Number the sources and ask for numbered citations**, so every claim can be checked.
3. **Use temperature 0** for answers you want to repeat, and ask for structured output (JSON) only where a program will read it, with a tolerant parser, because small models wrap JSON in prose.

## Questions and exercises

1. Why does the client use a timeout, and what should the application do when it expires?
2. Why is a *fake* `ChatModel` more than a convenience for tests?
3. What changes if you want streaming replies, token by token? Which class and which protocol?
4. *Extend:* add a `HostedChat` class for an API of your choice, reading its key from the macOS Keychain with the standard `security` command, and register it in the factory. (You have to run it yourself.)
5. *Research:* on the model page of the model you chose, find the licence and the context length. Does your longest prompt fit?

Answers: [Appendix C, Chapter 9](appendix-c-answers.md#chapter-9).

---

[🏠 Contents](index.md) · [Next: Chapter 10 — The RAG Pipeline →](10-rag-pipeline.md)
