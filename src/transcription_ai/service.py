"""The requests"""

import asyncio
import logging
from collections.abc import AsyncIterable, Awaitable, Callable
from contextlib import AbstractContextManager
from typing import Protocol

import grpc
import numpy as np

from cvc.transcription.backend.transcription.v1 import transcription_pb2, transcription_pb2_grpc

from .speech import SAMPLE_RATE, Splitter, Utterance
from .whisper import Text

logger = logging.getLogger(__name__)

# The most samples in a chunk, 100 ms
_MAX_CHUNK = SAMPLE_RATE // 10

# How much has to be said before there is a new draft
_DRAFT_EVERY = SAMPLE_RATE

# How many finished utterances can wait for their text. After that we stop reading, so
# a client that sends too much has to wait.
_MAX_WAITING = 4


class Transcriber(Protocol):
    def stream(self) -> AbstractContextManager[None]: ...

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]: ...


class InvalidAudio(Exception):
    """The message can be sent to the client"""


def _to_segment(texts: list[Text]) -> transcription_pb2.Segment:
    """Makes one of them all"""
    return transcription_pb2.Segment(
        start_ms=texts[0].start * 1000 // SAMPLE_RATE,
        end_ms=texts[-1].end * 1000 // SAMPLE_RATE,
        text=" ".join(text.text for text in texts),
    )


class _Stream:
    """One client that is sending audio"""

    def __init__(self, transcriber: Transcriber, splitter: Splitter) -> None:
        self._transcriber = transcriber
        self._splitter = splitter
        # None is the end
        self._finished: asyncio.Queue[Utterance | None] = asyncio.Queue(_MAX_WAITING)
        # Only the newest is interesting, so there is never more than one
        self._draft: asyncio.Task[list[Text]] | None = None
        # How far the last draft came
        self._drafted = 0
        self._responses: asyncio.Queue[transcription_pb2.TranscribeStreamResponse | None] = asyncio.Queue()

    async def run(
        self,
        requests: AsyncIterable[transcription_pb2.TranscribeStreamRequest],
        send: Callable[[transcription_pb2.TranscribeStreamResponse], Awaitable[None]],
    ) -> None:
        """Until there are no more requests, and all of the text is sent"""
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._read(requests, tasks))
            tasks.create_task(self._finish())
            while (response := await self._responses.get()) is not None:
                await send(response)

    async def _read(
        self, requests: AsyncIterable[transcription_pb2.TranscribeStreamRequest], tasks: asyncio.TaskGroup
    ) -> None:
        expected = 0
        async for request in requests:
            chunk = request.chunk
            count = len(chunk.samples) // 2
            if len(chunk.samples) % 2 or not 0 < count <= _MAX_CHUNK:
                raise InvalidAudio("Every chunk needs 1 to 1600 samples of 2 bytes")
            if chunk.first_sample < expected:
                raise InvalidAudio("Chunks have to be in order, and can't overlap")
            expected = chunk.first_sample + count

            samples = np.frombuffer(chunk.samples, dtype="<i2").astype(np.float32) / 32768
            for utterance in self._splitter.add(chunk.first_sample, samples):
                await self._end_utterance(utterance)
            self._start_draft(tasks)
        for utterance in self._splitter.finish():
            await self._end_utterance(utterance)
        self._cancel_draft()
        await self._finished.put(None)

    async def _end_utterance(self, utterance: Utterance) -> None:
        # Its text is about to be final
        self._cancel_draft()
        await self._finished.put(utterance)

    def _cancel_draft(self) -> None:
        if self._draft is not None:
            self._draft.cancel()
            self._draft = None

    def _start_draft(self, tasks: asyncio.TaskGroup) -> None:
        if self._draft is not None or not self._finished.empty():
            return
        current = self._splitter.current
        if current is None:
            return
        end = current.start + len(current.samples)
        # It can have started after the last draft
        if end - max(self._drafted, current.start) < _DRAFT_EVERY:
            return
        self._drafted = end
        self._draft = tasks.create_task(self._make_draft(current))

    async def _make_draft(self, utterance: Utterance) -> None:
        texts = await self._transcriber.transcribe(utterance, is_draft=True)
        self._draft = None
        if texts:
            self._responses.put_nowait(transcription_pb2.TranscribeStreamResponse(draft=_to_segment(texts)))

    async def _finish(self) -> None:
        """Gets the final text, in order"""
        while (utterance := await self._finished.get()) is not None:
            texts = await self._transcriber.transcribe(utterance, is_draft=False)
            # Also if there isn't any, to remove the draft
            self._responses.put_nowait(
                transcription_pb2.TranscribeStreamResponse(final=[_to_segment([text]) for text in texts])
            )
        self._responses.put_nowait(None)


class TranscriptionBackend(transcription_pb2_grpc.TranscriptionBackendServicer):
    def __init__(self, transcriber: Transcriber, make_splitter: Callable[[], Splitter], max_streams: int) -> None:
        """
        :param make_splitter: Called for every stream
        """
        self._transcriber = transcriber
        self._make_splitter = make_splitter
        self._max_streams = max_streams
        self._open = 0

    async def TranscribeStream(
        self,
        request_iterator: AsyncIterable[transcription_pb2.TranscribeStreamRequest],
        context: grpc.aio.ServicerContext,
    ) -> None:
        """Turns audio into text until the client stops sending. It's canceled when the
        client leaves."""
        # Never log what is said
        if self._open >= self._max_streams:
            logger.warning("Refused TranscribeStream, there are already %d streams open", self._max_streams)
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Too many recordings at once. Try again later.")
        self._open += 1
        logger.info("Started transcribing, %d of %d streams are open", self._open, self._max_streams)
        problem: tuple[grpc.StatusCode, str] | None = None
        try:
            # So the client knows right away that it's accepted
            await context.send_initial_metadata(())
            # The model may have to be loaded first. The audio waits for it in the stream.
            with self._transcriber.stream():
                await _Stream(self._transcriber, self._make_splitter()).run(request_iterator, context.write)
        except ExceptionGroup as group:
            if invalid := group.subgroup(InvalidAudio):
                problem = grpc.StatusCode.INVALID_ARGUMENT, str(invalid.exceptions[0])
            else:
                logger.error("Problem transcribing", exc_info=group)
                problem = grpc.StatusCode.UNAVAILABLE, "Unable to transcribe. Try again later."
        finally:
            self._open -= 1
            logger.info("Stopped transcribing, %d of %d streams are open", self._open, self._max_streams)
        if problem is not None:
            await context.abort(*problem)
