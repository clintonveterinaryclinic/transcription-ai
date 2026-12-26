"""TranscribeStream with a real client and server, and a fake Whisper"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager

import grpc
import numpy as np
import pytest

from cvc.transcription.backend.transcription.v1 import transcription_pb2, transcription_pb2_grpc
from cvc.transcription.microphone.v1 import types_pb2
from transcription_ai import service
from transcription_ai.service import TranscriptionBackend
from transcription_ai.speech import Splitter, Utterance
from transcription_ai.whisper import Text

Request = transcription_pb2.TranscribeStreamRequest
CHUNK = 640


class FakeWhisper:
    """Says how long an utterance is"""

    def __init__(self) -> None:
        self.asked: list[tuple[Utterance, bool]] = []
        # Text that is final waits for this
        self.ready = asyncio.Event()
        self.ready.set()
        self.error: Exception | None = None
        self.streams = 0

    @contextmanager
    def stream(self) -> Iterator[None]:
        self.streams += 1
        try:
            yield
        finally:
            self.streams -= 1

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]:
        assert self.streams
        self.asked.append((utterance, is_draft))
        if not is_draft:
            await self.ready.wait()
        if self.error is not None:
            raise self.error
        end = utterance.start + len(utterance.samples)
        return [Text(utterance.start, end, f"{'draft' if is_draft else 'final'} {len(utterance.samples)}")]


@asynccontextmanager
async def connect(whisper: FakeWhisper, max_streams: int = 4) -> AsyncIterator[tuple[Callable, TranscriptionBackend]]:
    backend = TranscriptionBackend(whisper, lambda: Splitter(lambda window: float(window.mean() * 2)), max_streams)
    server = grpc.aio.server()
    transcription_pb2_grpc.add_TranscriptionBackendServicer_to_server(backend, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            yield transcription_pb2_grpc.TranscriptionBackendStub(channel).TranscribeStream, backend
    finally:
        await server.stop(None)


def chunk(first_sample: int, is_talking: bool, count: int = CHUNK) -> Request:
    samples = np.full(count, 32767 if is_talking else 0, dtype="<i2")
    return Request(chunk=types_pb2.AudioChunk(samples=samples.tobytes(), first_sample=first_sample))


def audio(*parts: tuple[bool, float]) -> list[Request]:
    """Every part is if someone is talking, and for how many seconds"""
    talking = [is_talking for is_talking, seconds in parts for _ in range(round(seconds * 25))]
    return [chunk(index * CHUNK, is_talking) for index, is_talking in enumerate(talking)]


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def run(test: Callable[[], object]) -> None:
    async def with_timeout() -> None:
        async with asyncio.timeout(20):
            await test()

    asyncio.run(with_timeout())


async def status(call: grpc.aio.StreamStreamCall) -> tuple[grpc.StatusCode, str]:
    with pytest.raises(grpc.aio.AioRpcError) as error:
        async for _ in call:
            pass
    return error.value.code(), error.value.details()


def test_final_text_in_order() -> None:
    async def test() -> None:
        whisper = FakeWhisper()
        async with connect(whisper) as (transcribe, backend):
            responses = [r async for r in transcribe(audio((False, 1), (True, 2), (False, 2), (True, 0.5)))]
            finals = [segment for response in responses for segment in response.final]
            assert len(finals) == 2
            first, second = finals
            assert first.text.startswith("final")
            # With a bit of padding
            assert 700 <= first.start_ms <= 1000 and 3000 <= first.end_ms <= 3300
            # Also what wasn't finished when the client stopped sending
            assert 4700 <= second.start_ms <= 5000 and 5500 <= second.end_ms <= 5532
            assert not responses[-1].HasField("draft")
            await until(lambda: backend._open == 0 and whisper.streams == 0)

    run(test)


def test_drafts_while_talking() -> None:
    async def test() -> None:
        whisper = FakeWhisper()
        async with connect(whisper) as (transcribe, _):
            call = transcribe()
            for request in audio((True, 3.2)):
                await call.write(request)
                await asyncio.sleep(0.001)
            for seconds in (1, 2, 3):
                response = await call.read()
                assert not response.final
                assert response.draft.text.startswith("draft")
                assert seconds * 1000 <= response.draft.end_ms <= seconds * 1000 + 200
            await call.done_writing()
            response = await call.read()
            assert response.final[0].text.startswith("final") and not response.HasField("draft")
            assert await call.read() is grpc.aio.EOF

    run(test)


def test_no_drafts_while_the_final_text_is_late() -> None:
    async def test() -> None:
        whisper = FakeWhisper()
        whisper.ready.clear()
        async with connect(whisper) as (transcribe, _):
            call = transcribe()
            # More than can wait, so the client has to
            requests = audio(*[(True, 0.5), (False, 1)] * (service._MAX_WAITING + 3))
            writing = asyncio.create_task(write_all(call, requests))
            finals = lambda: sum(not is_draft for _, is_draft in whisper.asked)
            await until(lambda: finals() == 1)
            await asyncio.sleep(0.3)
            assert finals() == 1
            # One for each of the first two utterances, before they ended
            assert len(whisper.asked) <= 3
            whisper.ready.set()
            await writing
            starts = [segment.start_ms async for response in call for segment in response.final]
            assert len(starts) == service._MAX_WAITING + 3
            assert starts == sorted(starts)

    async def write_all(call: grpc.aio.StreamStreamCall, requests: list[Request]) -> None:
        for request in requests:
            await call.write(request)
        await call.done_writing()

    run(test)


@pytest.mark.parametrize(
    "requests",
    [
        [Request()],
        [Request(chunk=types_pb2.AudioChunk(samples=b"123"))],
        [chunk(0, False, 1601)],
        [chunk(0, False), chunk(CHUNK - 1, False)],
        [chunk(-1, False)],
    ],
)
def test_invalid_audio(requests: list[Request]) -> None:
    async def test() -> None:
        async with connect(FakeWhisper()) as (transcribe, backend):
            code, details = await status(transcribe(requests))
            assert code == grpc.StatusCode.INVALID_ARGUMENT
            assert "hunk" in details
            await until(lambda: backend._open == 0)

    run(test)


def test_problem_with_whisper() -> None:
    async def test() -> None:
        whisper = FakeWhisper()
        whisper.error = RuntimeError("CUDA out of memory")
        async with connect(whisper) as (transcribe, backend):
            call = transcribe()
            # Not more than it needs for a draft. If the stream ends while we are sending,
            # the client of Python reports that instead of the real status.
            for request in audio((True, 1.04)):
                await call.write(request)
            # Doesn't tell the client what it was
            assert await status(call) == (
                grpc.StatusCode.UNAVAILABLE,
                "Unable to transcribe. Try again later.",
            )
            await until(lambda: backend._open == 0)

    run(test)


def test_limit_and_leaving() -> None:
    async def test() -> None:
        async with connect(FakeWhisper(), max_streams=1) as (transcribe, backend):
            call = transcribe()
            # Before there is any audio, so the client knows that it works
            await call.initial_metadata()
            assert backend._open == 1
            await call.write(chunk(0, True))
            assert (await status(transcribe([])))[0] == grpc.StatusCode.RESOURCE_EXHAUSTED

            call.cancel()
            await until(lambda: backend._open == 0)
            assert [r async for r in transcribe(audio((False, 1)))] == []

    run(test)
