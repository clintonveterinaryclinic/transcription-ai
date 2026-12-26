"""Asks the LLM. It runs in llama.cpp, which is another process with an HTTP server."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, aclosing
from typing import Protocol

import httpx2

from .scheduler import Kind, Preempted, SchedulerError

logger = logging.getLogger(__name__)

# Tokens, about 1500 words. Without a limit it could go on forever.
_MAX_ANSWER = 2048

_CUT_OFF = "\n\n(This answer was too long, so the rest is missing.)"

# How often an answer goes on after it was stopped. Only so it can't go on forever, if it's
# the answer that makes llama.cpp crash.
_MAX_TRIES = 50


class LlmError(Exception):
    """It can't answer right now. Never has text of the chat in it."""


class TooLongError(LlmError):
    """The chat doesn't fit in the memory of the model"""


class Scheduler(Protocol):
    def use(self, kind: Kind) -> AbstractAsyncContextManager[str]: ...


class Llm:
    def __init__(self, scheduler: Scheduler, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        """
        :param scheduler: Knows where llama.cpp is
        :param transport: Only for tests
        """
        self._scheduler = scheduler
        self._client = httpx2.AsyncClient(
            transport=transport,
            # Answers can wait for others, and a long chat takes a while to read. The
            # transcription server stops waiting after 10 minutes.
            timeout=httpx2.Timeout(10, read=600),
            # The chats are private, so never send them to a proxy from the environment
            trust_env=False,
        )

    async def answer(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Gets the answer in pieces, while it's being written. If transcribing needs the
        graphics card, it waits, and goes on where it was. Stops writing it when this is closed.

        :param messages: The way OpenAI does it, each with a role and content
        """
        written: list[str] = []
        for _ in range(_MAX_TRIES):
            try:
                async with (
                    self._scheduler.use(Kind.LLM) as url,
                    aclosing(self._write(url, messages, written)) as pieces,
                ):
                    async for text in pieces:
                        written.append(text)
                        yield text
                return
            except Preempted:
                logger.info("An answer was stopped after %d pieces, and goes on later", len(written))
            except SchedulerError as error:
                raise LlmError(str(error)) from None
        raise LlmError("The answer was stopped too often")

    async def _write(self, url: str, messages: list[dict[str, str]], written: list[str]) -> AsyncIterator[str]:
        """
        :param written: The start of the answer, if there is one. Every piece is about a token.
        """
        if len(written) >= _MAX_ANSWER:
            yield _CUT_OFF
            return
        if written:
            # llama.cpp goes on with the last message if it's from the assistant
            messages = [*messages, {"role": "assistant", "content": "".join(written)}]
        request = {
            "messages": messages,
            "stream": True,
            "max_tokens": _MAX_ANSWER - len(written),
            # It has to stick to the facts
            "temperature": 0.2,
            # Thinking first makes everyone wait a lot longer
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            async with self._client.stream("POST", f"{url}/v1/chat/completions", json=request) as response:
                if response.status_code != 200:
                    raise _to_error(response.status_code, await response.aread())
                is_complete = False
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if "error" in event:
                        raise _to_error(event["error"].get("code"), data.encode())
                    for choice in event.get("choices", ()):
                        if text := choice["delta"].get("content"):
                            yield text
                        if reason := choice.get("finish_reason"):
                            is_complete = True
                            if reason == "length":
                                yield _CUT_OFF
                if not is_complete:
                    raise LlmError("llama.cpp stopped in the middle of an answer")
        except (httpx2.HTTPError, ValueError, KeyError) as error:
            # Only the type, the message can have a part of the answer in it
            raise LlmError(f"Unable to use llama.cpp: {type(error).__name__}") from None


def _to_error(code: int | None, body: bytes) -> LlmError:
    try:
        kind = json.loads(body)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        kind = "unknown"
    if kind == "exceed_context_size_error":
        return TooLongError("The chat is too long")
    return LlmError(f"llama.cpp refused with {code}, {kind}")
