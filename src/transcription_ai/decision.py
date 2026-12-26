"""Picks answers with Strands Decider, a model that can only pick from options.

It runs in llama.cpp, which reads the text and the question. This has the last part of the
model, which compares the end of every option with the end of the question. The prompt and
the numbers have to be exactly like in strands-decider, because it was trained that way.
"""

import asyncio
import json
import math
import textwrap
import unicodedata
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx2
import numpy as np

# Tokens that it can read at once, with the question. It wasn't tested with more.
WINDOW = 4096

# Longer texts are read in parts. This many tokens are in both, so an answer that is right
# at the end of one isn't cut in half.
_OVERLAP = 256

# How many questions llama.cpp gets at once. It has to have the next one ready.
_AT_ONCE = 4

# From strands_decider_config.json
_TEMPERATURE = 0.8629556148274228

_NOT_MENTIONED = "Not mentioned", "the state does not say this"


class DecisionError(Exception):
    """It can't decide right now. Never has what was said in it."""


class TooLongError(DecisionError):
    """The question is too long for the model"""


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    # Index of the option. None if it wasn't mentioned.
    option: int | None

    # From 0 to 1
    confidence: float


@dataclass
class Progress:
    """What was already read, so nothing is read twice if it has to start again"""

    # The probabilities of the options by part and question. The last one is not mentioned.
    read: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)


class Head:
    def __init__(self, path: Path | str) -> None:
        """:param path: head.safetensors"""
        data = Path(path).read_bytes()
        # The format is the length of the header, the header, and then the numbers
        start = 8 + int.from_bytes(data[:8], "little")
        self._weights = {
            name: np.frombuffer(data[start:][slice(*about["data_offsets"])], _type(about["dtype"]))
            .reshape(about["shape"])
            .astype(np.float32)
            for name, about in json.loads(data[8:start]).items()
            if name != "__metadata__"
        }

    def compare(self, hidden: np.ndarray) -> np.ndarray:
        """Gets the probability of every option.

        :param hidden: A row for the end of every option, and the last one is the end of the
            question
        """
        weights = self._weights
        spread = np.sqrt(hidden.var(-1, keepdims=True) + 1e-5)
        normal = (hidden - hidden.mean(-1, keepdims=True)) / spread * weights["norm.weight"] + weights["norm.bias"]
        query = weights["q.weight"] @ normal[-1] + weights["q.bias"]
        keys = normal[:-1] @ weights["k.weight"].T + weights["k.bias"]
        scores = keys @ query / math.sqrt(len(query)) / _TEMPERATURE
        exp = np.exp(scores - scores.max())
        return exp / exp.sum()


def _type(name: str) -> str:
    return {"F32": "<f4", "F16": "<f2"}[name]


def combine(parts: Sequence[np.ndarray]) -> Decision:
    """Makes one decision from the probabilities of every part of the text.

    Most parts don't mention it, and that says nothing about the others. So it's as mentioned
    as in the part that is most sure. If parts disagree, then it's less sure.
    """
    options = np.sum([part[:-1] for part in parts], axis=0)
    not_mentioned = min(float(part[-1]) for part in parts)
    options = options / options.sum() * (1 - not_mentioned)
    best = int(options.argmax())
    if not_mentioned >= options[best]:
        return Decision(None, not_mentioned)
    return Decision(best, float(options[best]))


class Decider:
    def __init__(self, head: Head, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        """:param transport: Only for tests"""
        self._head = head
        self._transport = transport

    async def decide(
        self, url: str, lines: Sequence[str], questions: Sequence[Question], progress: Progress
    ) -> AsyncIterator[tuple[int, Decision]]:
        """Decides all questions at once, and gets every decision as soon as it's there.

        :param url: Of llama.cpp with the model
        :param lines: Of the text. Can be longer than the model can read at once.
        :param progress: Use the same one to go on after it failed
        """
        client = httpx2.AsyncClient(
            base_url=url, transport=self._transport, timeout=httpx2.Timeout(10, read=300, pool=None), trust_env=False
        )
        async with client:
            try:
                prompts = await asyncio.gather(*(self._prepare(client, question) for question in questions))
                room = WINDOW - max(len(tokens) for tokens, _ in prompts)
                parts = await self._split(client, lines, room)
                limit = asyncio.Semaphore(_AT_ONCE)

                async def read(part: int, question: int) -> int:
                    if (part, question) not in progress.read:
                        async with limit:
                            hidden = await self._read(client, parts[part], *prompts[question])
                        progress.read[part, question] = self._head.compare(hidden)
                    return question

                # One question after the other, so the first answers are there early
                async with _all(
                    read(part, question) for question in range(len(questions)) for part in range(len(parts))
                ) as tasks:
                    left = [len(parts)] * len(questions)
                    for task in asyncio.as_completed(tasks):
                        question = await task
                        left[question] -= 1
                        if not left[question]:
                            yield question, combine([progress.read[part, question] for part in range(len(parts))])
            except (httpx2.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                # Only the type, the message can have a part of the text in it
                raise DecisionError(f"Unable to use llama.cpp: {type(error).__name__}") from None

    async def _prepare(self, client: httpx2.AsyncClient, question: Question) -> tuple[list[int], list[int]]:
        """Gets the tokens of a question, and where the last one of every option is"""
        text = f'<question type="choice">\nSelect exactly one option.\n{_normal(question.text)}\n<options>\n'
        ends = []
        for number, (name, about) in enumerate([*((option, "") for option in question.options), _NOT_MENTIONED], 1):
            text += f"{number}. {_normal(name)}" + (f" \u2014 {about}" if about else "")
            ends.append(len(text.encode()))
            text += "\n"
        text += "</options>\n</question>\n<answer>"
        tokens = await _tokenize(client, text)
        last, position, index = [], 0, 0
        for end in ends:
            # The last token that is completely inside of the line
            while position + tokens[index][1] <= end:
                position += tokens[index][1]
                index += 1
            last.append(index - 1)
        return [token for token, _ in tokens], [*last, len(tokens) - 1]

    async def _split(self, client: httpx2.AsyncClient, lines: Sequence[str], room: int) -> list[list[int]]:
        """Makes parts of the text that fit in this many tokens"""
        # Nobody talks this long without a new line, but then it can still be split
        short = [part for line in lines for part in textwrap.wrap(_normal(line), 1000)] or [""]
        # For the tags around it, and because tokens are different at the end of a part
        room -= 32
        if room < 2 * _OVERLAP:
            raise TooLongError("A question is too long")

        sizes = [0] * len(short)
        line = 0
        for _, size, breaks in await _tokenize(client, "\n".join(short), count_breaks=True):
            sizes[line] += 1
            line = min(line + breaks, len(short) - 1)

        parts, start = [], 0
        while True:
            end, used = start, 0
            while end < len(short) and (end == start or used + sizes[end] <= room):
                used += sizes[end]
                end += 1
            parts.append("\n".join(short[start:end]))
            if end == len(short):
                break
            # Go back a bit, but always further than the last part started
            next_start, shared = end, 0
            while next_start - 1 > start and shared + sizes[next_start - 1] <= _OVERLAP:
                next_start -= 1
                shared += sizes[next_start]
            start = next_start
        states = await asyncio.gather(*(_tokenize(client, f"<state>\n{part}\n</state>\n") for part in parts))
        return [[token for token, _ in tokens] for tokens in states]

    async def _read(self, client: httpx2.AsyncClient, state: list[int], tokens: list[int], ends: list[int]) -> np.ndarray:
        """Gets what the model thinks at the end of every option, and at the end"""
        result = await _post(client, "/embedding", {
            "content": state + tokens,
            "embd_normalize": -1,
            "pool_unit": "token",
            "pool_groups": [[[len(state) + end, len(state) + end + 1]] for end in ends],
        })
        hidden = np.array(result[0]["embedding"], np.float32)
        if len(hidden) != len(ends):
            raise ValueError
        return hidden


class _all:
    """Starts everything, and stops what is left at the end"""

    def __init__(self, work) -> None:
        self._work = work

    async def __aenter__(self) -> list[asyncio.Task]:
        self._tasks = [asyncio.ensure_future(work) for work in self._work]
        return self._tasks

    async def __aexit__(self, *_) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


def _normal(text: str) -> str:
    # On one line, and it can't look like the tags of the prompt
    return " ".join(unicodedata.normalize("NFC", text).split()).replace("<", "(").replace(">", ")")


async def _tokenize(client: httpx2.AsyncClient, text: str, count_breaks: bool = False) -> list[tuple[int, ...]]:
    """Gets every token with how many bytes it is, and how many line breaks it has"""
    result = await _post(client, "/tokenize", {"content": text, "add_special": False, "parse_special": True, "with_pieces": True})
    found = []
    for token in result["tokens"]:
        # It's a list of bytes if it's only a part of a character
        piece = token["piece"].encode() if isinstance(token["piece"], str) else bytes(token["piece"])
        found.append((token["id"], len(piece), piece.count(b"\n")) if count_breaks else (token["id"], len(piece)))
    return found


async def _post(client: httpx2.AsyncClient, path: str, request: dict):
    response = await client.post(path, json=request)
    if response.status_code != 200:
        raise DecisionError(f"llama.cpp refused {path} with {response.status_code}")
    return response.json()
