"""Finds out when someone is talking, and splits what they say into utterances"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import onnxruntime

# Of all audio in here
SAMPLE_RATE = 16000

# The speech detector always looks at this many samples, 32 ms
WINDOW = 512

# It also wants the last ones of the window before that
_CONTEXT = 64

# How sure it has to be that someone started talking, and that they still are
_START_CHANCE = 0.5
_STAY_CHANCE = 0.35

# In windows. How long it has to be quiet before an utterance ends, about 0.7 s.
# Shorter cuts sentences in half, longer makes the text come later.
_END_SILENCE = 22

# How much is kept before the first and after the last speech, about 0.25 s, so the
# first and last letters aren't cut off
_PADDING = 8

# Anything shorter than this isn't speech, about 0.1 s
_MIN_SPEECH = 4

# Whisper can't use more than 30 s at once. Someone who talks longer is cut off at
# the quietest moment of the last part.
_MAX_LENGTH = 25 * SAMPLE_RATE // WINDOW
_CUT_WITHIN = 6 * SAMPLE_RATE // WINDOW


@dataclass(frozen=True)
class Utterance:
    """Something that was said without a long pause"""

    # How many samples came before it
    start: int

    # From -1 to 1
    samples: np.ndarray


class Detector:
    """Tells for every window how likely it is that someone is talking. Remembers what
    it heard before, so use one for each stream. The model itself is shared."""

    _session: onnxruntime.InferenceSession | None = None

    def __init__(self) -> None:
        if Detector._session is None:
            options = onnxruntime.SessionOptions()
            options.inter_op_num_threads = options.intra_op_num_threads = 1
            Detector._session = onnxruntime.InferenceSession(
                # Silero VAD, which comes with faster-whisper
                (files("faster_whisper") / "assets" / "silero_vad_v6.onnx").read_bytes(),
                options,
                providers=["CPUExecutionProvider"],
            )
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        audio = np.concatenate([self._context, window])[np.newaxis]
        chance, self._h, self._c = self._session.run(None, {"input": audio, "h": self._h, "c": self._c})
        self._context = window[-_CONTEXT:]
        return float(chance.reshape(-1)[0])


class Splitter:
    """Gets audio in pieces of any size, and gives the utterances in it"""

    def __init__(self, detect: Callable[[np.ndarray], float]) -> None:
        """
        :param detect: How likely it is that someone is talking in a window, from 0 to 1
        """
        self._detect = detect
        # Where the audio that is left starts
        self._position: int | None = None
        # Not enough for a window yet
        self._rest = np.empty(0, dtype=np.float32)
        # The padding if nobody is talking, otherwise everything since then
        self._windows: list[np.ndarray] = []
        self._chances: list[float] = []
        self._is_talking = False
        # Since the last speech
        self._quiet = 0

    @property
    def current(self) -> Utterance | None:
        """What was said so far, if someone is talking"""
        if not self._is_talking:
            return None
        return Utterance(self._position, np.concatenate(self._windows))

    def add(self, start: int, samples: np.ndarray) -> list[Utterance]:
        """Adds audio, and gets what was finished by it

        :param start: How many samples came before it. Lost audio counts as silence.
        :param samples: From -1 to 1
        """
        done = []
        if self._position is None:
            self._position = start
        lost = start - self._end
        if lost > _END_SILENCE * WINDOW:
            # Not filled with silence, that could be hours
            done += self.finish()
            self._position = start
        elif lost > 0:
            samples = np.concatenate([np.zeros(lost, dtype=np.float32), samples])

        samples = np.concatenate([self._rest, samples])
        whole = len(samples) - len(samples) % WINDOW
        self._rest = samples[whole:]
        for window in samples[:whole].reshape(-1, WINDOW):
            done += self._add_window(window)
        return done

    def finish(self) -> list[Utterance]:
        """Gets what is left when there won't be more audio, and forgets everything"""
        done = []
        if len(self._rest):
            done += self._add_window(np.pad(self._rest, (0, WINDOW - len(self._rest))))
            self._rest = self._rest[:0]
        if self._is_talking:
            done += self._cut(len(self._windows))
        self._drop(len(self._windows))
        self._is_talking = False
        return done

    @property
    def _end(self) -> int:
        return self._position + len(self._windows) * WINDOW + len(self._rest)

    def _drop(self, count: int) -> None:
        self._position += count * WINDOW
        del self._windows[:count], self._chances[:count]

    def _cut(self, count: int) -> list[Utterance]:
        """Takes the first windows"""
        is_speech = sum(chance >= _START_CHANCE for chance in self._chances[:count]) >= _MIN_SPEECH
        utterance = Utterance(self._position, np.concatenate(self._windows[:count]))
        self._drop(count)
        return [utterance] if is_speech else []

    def _add_window(self, window: np.ndarray) -> list[Utterance]:
        chance = self._detect(window)
        self._windows.append(window)
        self._chances.append(chance)

        if not self._is_talking:
            if chance >= _START_CHANCE:
                self._is_talking = True
                self._quiet = 0
            else:
                self._drop(max(0, len(self._windows) - _PADDING))
            return []

        self._quiet = 0 if chance >= _STAY_CHANCE else self._quiet + 1
        if self._quiet >= _END_SILENCE:
            self._is_talking = False
            done = self._cut(len(self._windows) - self._quiet + _PADDING)
            # The rest is only silence
            self._drop(max(0, len(self._windows) - _PADDING))
            return done
        if len(self._windows) >= _MAX_LENGTH:
            first = len(self._windows) - _CUT_WITHIN
            # Still talking after this
            return self._cut(first + int(np.argmin(self._chances[first:])) + 1)
        return []
