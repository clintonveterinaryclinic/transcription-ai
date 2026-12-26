"""Turns utterances into text with Whisper. There is one model, shared by everyone."""

import asyncio
import ctypes
import itertools
import logging
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, files

import numpy as np
from faster_whisper import WhisperModel

from .config import Config
from .speech import SAMPLE_RATE, Utterance

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Text:
    """Something that was said, and when. In samples since the start of the stream."""

    start: int
    end: int
    text: str


def _load_cuda() -> None:
    """CTranslate2 only looks for the CUDA libraries in the operating system, unless they
    are loaded already. The ones from pip are somewhere else."""
    for package, names in (
        ("nvidia-cublas-cu12", ("libcublasLt.so.12", "libcublas.so.12")),
        ("nvidia-cudnn-cu12", ("libcudnn.so.9",)),
    ):
        try:
            found = {file.name: file.locate() for file in files(package) or ()}
        except PackageNotFoundError:
            logger.info("%s isn't installed, using the one from the operating system", package)
            continue
        for name in names:
            ctypes.CDLL(str(found[name]), mode=ctypes.RTLD_GLOBAL)


class Whisper:
    """Does one utterance at a time, because the graphics card isn't faster with more.
    Text that is final goes before drafts."""

    def __init__(self, config: Config) -> None:
        """Loads the model, which can take a while"""
        self._language = config.language
        if config.whisper_device == "cuda":
            _load_cuda()
        self._model = WhisperModel(
            config.whisper_model,
            device=config.whisper_device,
            device_index=config.whisper_device_index,
            compute_type=config.whisper_compute_type,
        )
        # The first one is slow
        self._transcribe(Utterance(0, np.zeros(SAMPLE_RATE, dtype=np.float32)), is_draft=False)

        # If it's a draft, the order they came in, and the rest
        self._waiting: queue.PriorityQueue[tuple[bool, int, Utterance, Future[list[Text]]]] = queue.PriorityQueue()
        self._count = itertools.count()
        threading.Thread(target=self._run, name="whisper", daemon=True).start()

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]:
        """Gets the text, sorted by time. Empty if nothing was said after all.

        :param is_draft: Faster, but makes more mistakes
        """
        future: Future[list[Text]] = Future()
        self._waiting.put((is_draft, next(self._count), utterance, future))
        # Canceling this also cancels the future, so it's skipped if it didn't start yet
        return await asyncio.wrap_future(future)

    def _run(self) -> None:
        while True:
            is_draft, _, utterance, future = self._waiting.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self._transcribe(utterance, is_draft))
            except Exception as error:
                future.set_exception(error)

    def _transcribe(self, utterance: Utterance, is_draft: bool) -> list[Text]:
        segments, _ = self._model.transcribe(
            utterance.samples,
            language=self._language,
            beam_size=1 if is_draft else 5,
            # Tries again with these if the text looks wrong. A draft is replaced anyway.
            temperature=0.0 if is_draft else [0.0, 0.2, 0.4, 0.6],
            # It can get stuck repeating itself otherwise
            condition_on_previous_text=False,
            without_timestamps=is_draft,
        )
        end = utterance.start + len(utterance.samples)
        return [
            Text(
                start=min(utterance.start + round(segment.start * SAMPLE_RATE), end),
                # Whisper always thinks that it's 30 s
                end=min(utterance.start + round(segment.end * SAMPLE_RATE), end),
                text=text,
            )
            for segment in segments
            if (text := segment.text.strip())
        ]
