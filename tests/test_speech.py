"""Splitting audio into utterances, with audio that is 1 when someone talks"""

import numpy as np
import pytest

from transcription_ai import speech
from transcription_ai.speech import SAMPLE_RATE, WINDOW, Detector, Splitter, Utterance

# In windows
PADDING, END = speech._PADDING, speech._END_SILENCE


def windows(*parts: tuple[float, int]) -> np.ndarray:
    """Every part is how loud it is, and how many windows"""
    return np.concatenate([np.full(count * WINDOW, value, dtype=np.float32) for value, count in parts])


def loudness(window: np.ndarray) -> float:
    return float(window.mean())


def split(audio: np.ndarray, size: int = 640, start: int = 0) -> list[Utterance]:
    splitter = Splitter(loudness)
    done = []
    for position in range(0, len(audio), size):
        done += splitter.add(start + position, audio[position : position + size])
    return done + splitter.finish()


@pytest.mark.parametrize("size", [1, 640, 1600])
def test_two_utterances(size: int) -> None:
    audio = windows((0, 20), (1, 30), (0, 40), (1, 10), (0, 40))
    if size == 1:
        # Slow, and only the first is enough
        audio = audio[: 80 * WINDOW]
    first, *others = split(audio, size)
    assert first.start == (20 - PADDING) * WINDOW
    assert first.start + len(first.samples) == (50 + PADDING) * WINDOW
    if size != 1:
        (second,) = others
        assert second.start == (90 - PADDING) * WINDOW
        assert len(second.samples) == (10 + 2 * PADDING) * WINDOW


def test_keeps_the_time_of_the_stream() -> None:
    audio = windows((0, 20), (1, 30), (0, 40))
    assert split(audio, start=1_000_000)[0].start == split(audio)[0].start + 1_000_000


def test_short_pauses_and_noises() -> None:
    # A pause in a sentence
    assert len(split(windows((1, 20), (0, END - 1), (1, 20)))) == 1
    # A click isn't speech
    assert split(windows((0, 20), (1, 2), (0, 40))) == []
    assert split(windows((0, 1000))) == []


def test_the_end_is_not_lost() -> None:
    audio = np.concatenate([windows((1, 20)), np.ones(100, dtype=np.float32)])
    (utterance,) = split(audio)
    assert len(utterance.samples) == 21 * WINDOW


def test_long_speech_is_cut_at_the_quietest_moment() -> None:
    audio = windows((1, speech._MAX_LENGTH - 50), (0.6, 1), (1, 300))
    first, second = split(audio)
    assert len(first.samples) == (speech._MAX_LENGTH - 49) * WINDOW
    # Nothing is lost or used twice
    assert second.start == len(first.samples)
    assert second.start + len(second.samples) == len(audio)


def test_never_longer_than_whisper_can_use() -> None:
    done = split(windows((1, 4000)))
    assert sum(len(utterance.samples) for utterance in done) == 4000 * WINDOW
    assert max(len(utterance.samples) for utterance in done) <= 25 * SAMPLE_RATE


def test_lost_audio() -> None:
    # A little is silence, so it stays one utterance
    splitter = Splitter(loudness)
    assert splitter.add(0, windows((1, 20))) == []
    assert splitter.add(22 * WINDOW, windows((1, 20))) == []
    (utterance,) = splitter.finish()
    assert len(utterance.samples) == 42 * WINDOW

    # A lot ends it, without making hours of silence
    splitter = Splitter(loudness)
    splitter.add(0, windows((1, 20)))
    (first,) = splitter.add(10**12, windows((1, 20)))
    assert (first.start, len(first.samples)) == (0, 20 * WINDOW)
    (second,) = splitter.finish()
    assert second.start == 10**12


def test_current() -> None:
    splitter = Splitter(loudness)
    splitter.add(0, windows((0, 20)))
    assert splitter.current is None
    splitter.add(20 * WINDOW, windows((1, 5)))
    assert len(splitter.current.samples) == (5 + PADDING) * WINDOW


def test_the_real_detector_ignores_noise() -> None:
    detect = Detector()
    noise = np.random.default_rng(1).normal(0, 0.01, 100 * WINDOW).astype(np.float32)
    assert max(detect(window) for window in noise.reshape(-1, WINDOW)) < 0.5
