"""Chat with a real client and server, and a fake llama.cpp"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import grpc
import httpx2
import pytest

from cvc.transcription.backend.chat.v1 import chat_pb2, chat_pb2_grpc
from cvc.transcription.chat.v1.types_pb2 import AI, CONTEXT, USER, ChatChunk
from transcription_ai.chat import INSTRUCTIONS, ChatBackend, InvalidChat, to_messages
from transcription_ai.llm import Llm
from transcription_ai.scheduler import Kind, ModelUnavailable, Preempted

CHAT = [ChatChunk(actor=CONTEXT, text="0:01 The dog is fine"), ChatChunk(actor=USER, text="How is the dog?")]


def piece(text: str | None = None, reason: str | None = None) -> str:
    delta = {} if text is None else {"content": text}
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}) + "\n\n"


class FakeLlama:
    def __init__(self, *events: str, status: int = 200) -> None:
        self.events = events
        self.status = status
        self.requests: list[dict] = []
        # It waits for this before the last event
        self.ready = asyncio.Event()
        self.ready.set()
        self.is_stopped = False

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(self.status, content=self._stream())

    async def _stream(self) -> AsyncIterator[bytes]:
        try:
            for number, event in enumerate(self.events, 1):
                if number == len(self.events):
                    await self.ready.wait()
                yield event.encode()
        finally:
            self.is_stopped = True


class FakeScheduler:
    def __init__(self, stops: int = 0, is_broken: bool = False) -> None:
        # How many requests fail because of transcribing
        self.stops = stops
        self.is_broken = is_broken

    @asynccontextmanager
    async def use(self, kind: Kind) -> AsyncIterator[str]:
        assert kind is Kind.LLM
        if self.is_broken:
            raise ModelUnavailable("It doesn't work")
        try:
            yield "http://llama"
        except Exception as error:
            if not self.stops:
                raise
            self.stops -= 1
            raise Preempted("stopped") from error


@asynccontextmanager
async def connect(
    llama: FakeLlama | None, max_chats: int = 4, scheduler: FakeScheduler = FakeScheduler()
) -> AsyncIterator[tuple[Callable, ChatBackend]]:
    backend = ChatBackend(llama and Llm(scheduler, httpx2.MockTransport(llama.handle)), max_chats)
    server = grpc.aio.server()
    chat_pb2_grpc.add_ChatBackendServicer_to_server(backend, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            yield chat_pb2_grpc.ChatBackendStub(channel).Chat, backend
    finally:
        await server.stop(None)


def run(test: Callable[[], object]) -> None:
    async def with_timeout() -> None:
        async with asyncio.timeout(20):
            await test()

    asyncio.run(with_timeout())


async def status(call: grpc.aio.UnaryStreamCall) -> grpc.StatusCode:
    with pytest.raises(grpc.aio.AioRpcError) as error:
        async for _ in call:
            pass
    # What is in a chat can't leak into an error
    assert "secret" not in error.value.details()
    return error.value.code()


def test_answer_in_pieces() -> None:
    async def test() -> None:
        llama = FakeLlama(piece(), piece("It's "), piece("fine"), piece(reason="stop"), "data: [DONE]\n\n")
        async with connect(llama) as (chat, backend):
            assert [r.text async for r in chat(chat_pb2.ChatRequest(chunks=CHAT))] == ["It's ", "fine"]
            assert backend._open == 0
        (request,) = llama.requests
        assert request["stream"] and request["chat_template_kwargs"] == {"enable_thinking": False}
        system, user = request["messages"]
        assert system["role"] == "system" and system["content"].startswith(INSTRUCTIONS)
        assert system["content"].endswith("0:01 The dog is fine")
        assert user == {"role": "user", "content": "How is the dog?"}

    run(test)


def test_answer_that_is_cut_off() -> None:
    async def test() -> None:
        async with connect(FakeLlama(piece("It's"), piece(reason="length"))) as (chat, _):
            answer = "".join([r.text async for r in chat(chat_pb2.ChatRequest(chunks=CHAT))])
            assert answer.startswith("It's\n\n") and "too long" in answer

    run(test)


def test_goes_on_after_it_was_stopped() -> None:
    async def test() -> None:
        class LastOneWorks(FakeLlama):
            async def handle(self, request: httpx2.Request) -> httpx2.Response:
                if len(self.requests) == 2:
                    self.events = piece("."), piece(reason="stop")
                return await super().handle(request)

        llama = LastOneWorks(piece("It's "), piece("fine"))
        async with connect(llama, scheduler=FakeScheduler(stops=2)) as (chat, _):
            pieces = [r.text async for r in chat(chat_pb2.ChatRequest(chunks=CHAT))]
            assert pieces == ["It's ", "fine", "It's ", "fine", "."]
        first, second, third = llama.requests
        assert second["messages"][:-1] == first["messages"] == third["messages"][:-1]
        assert second["messages"][-1] == {"role": "assistant", "content": "It's fine"}
        assert third["messages"][-1] == {"role": "assistant", "content": "It's fineIt's fine"}
        assert first["max_tokens"] - third["max_tokens"] == 4

    run(test)


def test_llm_that_does_not_work() -> None:
    async def test() -> None:
        async with connect(FakeLlama(), scheduler=FakeScheduler(is_broken=True)) as (chat, _):
            assert await status(chat(chat_pb2.ChatRequest(chunks=CHAT))) == grpc.StatusCode.UNAVAILABLE

    run(test)


@pytest.mark.parametrize(
    ("llama", "code"),
    [
        (None, grpc.StatusCode.UNAVAILABLE),
        (FakeLlama("secret", status=500), grpc.StatusCode.UNAVAILABLE),
        (FakeLlama('{"error": {"type": "unavailable_error", "message": "secret"}}', status=503), grpc.StatusCode.UNAVAILABLE),
        (FakeLlama('{"error": {"type": "exceed_context_size_error"}}', status=400), grpc.StatusCode.OUT_OF_RANGE),
        (FakeLlama(piece("half")), grpc.StatusCode.UNAVAILABLE),
        (FakeLlama("data: secret\n\n"), grpc.StatusCode.UNAVAILABLE),
        (FakeLlama('data: {"error": {"code": 500, "message": "secret"}}\n\n'), grpc.StatusCode.UNAVAILABLE),
    ],
)
def test_problems(llama: FakeLlama | None, code: grpc.StatusCode, caplog: pytest.LogCaptureFixture) -> None:
    async def test() -> None:
        async with connect(llama) as (chat, backend):
            assert await status(chat(chat_pb2.ChatRequest(chunks=CHAT))) == code
            assert backend._open == 0
        assert "secret" not in caplog.text

    run(test)


def test_limit_and_leaving() -> None:
    async def test() -> None:
        llama = FakeLlama(piece("It's"), piece(reason="stop"))
        llama.ready.clear()
        async with connect(llama, max_chats=1) as (chat, backend):
            first = chat(chat_pb2.ChatRequest(chunks=CHAT))
            assert (await first.read()).text == "It's"
            assert await status(chat(chat_pb2.ChatRequest(chunks=CHAT))) == grpc.StatusCode.RESOURCE_EXHAUSTED
            first.cancel()
            # It doesn't go on for nobody
            while backend._open or not llama.is_stopped:
                await asyncio.sleep(0.01)

    run(test)


def test_messages() -> None:
    # The second one never got an answer
    chunks = [*CHAT, ChatChunk(actor=AI, text="Fine"), ChatChunk(actor=USER, text="a"), ChatChunk(actor=USER, text="b")]
    assert [(m["role"], m["content"]) for m in to_messages(chunks)[1:]] == [
        ("user", "How is the dog?"),
        ("assistant", "Fine"),
        ("user", "a\n\nb"),
    ]


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        CHAT[:1],
        [*CHAT, ChatChunk(actor=AI, text="Fine")],
        [*CHAT, CHAT[0], CHAT[1]],
        [CHAT[0], ChatChunk(actor=AI, text="Fine"), CHAT[1]],
        [ChatChunk(actor=USER, text=" ")],
        [ChatChunk(text="hi")],
    ],
)
def test_invalid(chunks: list[ChatChunk]) -> None:
    with pytest.raises(InvalidChat):
        to_messages(chunks)
