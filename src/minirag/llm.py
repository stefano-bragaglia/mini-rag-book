"""Talk to a language model through the OpenAI-compatible chat API that ``mlx_lm.server`` and others expose."""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence


class LlmError(Exception):
    """Signal that the language model could not be reached or answered with something unusable."""


class Message(TypedDict):
    """Hold one chat message.

    :ivar role: who speaks.
    :ivar content: what they say.
    """

    role: Literal["system", "user", "assistant"]
    content: str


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


class ScriptedChat:
    """Answer from a script instead of a model: for tests, demos and offline work.

    >>> chat = ScriptedChat(["first", "second"])
    >>> chat.complete([{"role": "user", "content": "hi"}]), chat.complete([])
    ('first', 'second')

    :param replies: either a list of replies, handed out in order, or a function of the conversation.
    """

    def __init__(self, replies: Sequence[str] | Callable[[Sequence[Message]], str]) -> None:
        self._replies = replies
        self._next = 0
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0, max_tokens: int = 512) -> str:  # noqa: ARG002
        """Return the next scripted reply, and remember the conversation.

        :param messages: the conversation so far.
        :param temperature: ignored.
        :param max_tokens: ignored.
        :return: the reply.
        :raises LlmError: if a list of replies has run out.
        """
        self.calls.append(list(messages))
        if callable(self._replies):
            return self._replies(messages)
        if self._next >= len(self._replies):
            raise LlmError("the script has no more replies")
        reply = self._replies[self._next]
        self._next += 1
        return reply
