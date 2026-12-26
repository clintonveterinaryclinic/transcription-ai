"""Turns utterances into text with Whisper. There is one model, shared by everyone. The
scheduler decides where it is."""

import asyncio
import ctypes
import itertools
import logging
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, files
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from .config import Config
from .speech import SAMPLE_RATE, Utterance

logger = logging.getLogger(__name__)

# The kinds of work, the first one goes first
_MOVE, _FINAL, _DRAFT = range(3)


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
    Text that is final goes before drafts, and moving the model before everything."""

    def __init__(self, config: Config) -> None:
        """It isn't loaded yet"""
        # It would try to download it otherwise
        self._file = Path(config.whisper_model, "model.bin")
        if not self._file.is_file():
            raise OSError(f"There is no model in {config.whisper_model}. Run: python tool/download_model.py")
        self._config = config
        self._model: WhisperModel | None = None
        # The number of the card that it's on, or was on before it went to the RAM. None is
        # the processor.
        self._card: int | None = None

        # What kind of work it is, the order they came in, and the rest
        self._waiting: queue.PriorityQueue[tuple[int, int, Callable[[], Any], Future[Any]]] = queue.PriorityQueue()
        self._count = itertools.count()
        threading.Thread(target=self._run, name="whisper", daemon=True).start()

    def estimate(self) -> int:
        """About how much memory it needs on a card in MiB, also while transcribing"""
        # The file has 2 bytes for every number
        size = self._file.stat().st_size // (1024 * 1024)
        return (size // 2 if self._config.whisper_compute_type.startswith("int8") else size) + 700

    async def load(self, card: int | None) -> None:
        """Returns when it's ready. Fast if it was on that card before, and is in the RAM now.

        :param card: The number that CUDA has for it, None for the processor
        """
        await self._do(_MOVE, partial(self._load, card))

    async def to_ram(self) -> None:
        """Makes room on the card"""
        await self._do(_MOVE, self._to_ram)

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]:
        """Gets the text, sorted by time. Empty if nothing was said after all. If it raises
        a RuntimeError, it has to be loaded again.

        :param is_draft: Faster, but makes more mistakes
        """
        return await self._do(_DRAFT if is_draft else _FINAL, partial(self._transcribe, utterance, is_draft))

    async def _do[T](self, kind: int, work: Callable[[], T]) -> T:
        future: Future[T] = Future()
        self._waiting.put((kind, next(self._count), work, future))
        # Canceling this also cancels the future, so it's skipped if it didn't start yet
        return await asyncio.wrap_future(future)

    def _run(self) -> None:
        while True:
            _, _, work, future = self._waiting.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(work())
            except Exception as error:
                future.set_exception(error)

    def _load(self, card: int | None) -> None:
        try:
            if self._model is not None and self._card == card:
                self._model.model.load_model()
                return
            # Before the new one, there may not be enough room for both
            self._model = None
            self._card = card
            if card is not None:
                _load_cuda()
            compute_type = self._config.whisper_compute_type
            self._model = WhisperModel(
                self._config.whisper_model,
                device="cpu" if card is None else "cuda",
                device_index=card or 0,
                # The processor can't use float16
                compute_type="int8" if card is None and "float16" in compute_type else compute_type,
            )
            # The first one is slow
            self._transcribe(Utterance(0, np.zeros(SAMPLE_RATE, dtype=np.float32)), is_draft=False)
        except Exception:
            self._model = None
            raise

    def _to_ram(self) -> None:
        if self._model is not None:
            self._model.model.unload_model(to_cpu=True)

    def _transcribe(self, utterance: Utterance, is_draft: bool) -> list[Text]:
        if self._model is None or not self._model.model.model_is_loaded:
            raise RuntimeError("Whisper isn't loaded")
        try:
            return self._to_texts(utterance, is_draft)
        except RuntimeError:
            # Out of memory, or something is wrong with the card. Start clean next time.
            self._model = None
            raise

    def _to_texts(self, utterance: Utterance, is_draft: bool) -> list[Text]:
        segments, _ = self._model.transcribe(
            utterance.samples,
            language=self._config.language,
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
