"""Only the model is fake, and the computer doesn't need a graphics card"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from transcription_ai import whisper as module
from transcription_ai.config import Config
from transcription_ai.speech import SAMPLE_RATE, Utterance
from transcription_ai.whisper import Text, Whisper


class FakeModel:
    made: list["FakeModel"] = []

    def __init__(self, path: str, **options: object) -> None:
        self.path, self.options, self.calls = path, options, []
        # What CTranslate2 has
        self.model = self
        self.model_is_loaded = True
        FakeModel.made.append(self)

    def load_model(self) -> None:
        self.model_is_loaded = True

    def unload_model(self, to_cpu: bool) -> None:
        assert to_cpu
        self.model_is_loaded = False

    def transcribe(self, samples: np.ndarray, **options: object) -> tuple[list[SimpleNamespace], None]:
        self.calls.append(options)
        # The end is always 30 s, and one is empty
        return [SimpleNamespace(start=0.5, end=30.0, text=" Hello "), SimpleNamespace(start=30.0, end=30.0, text=" ")], None


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setattr(module, "WhisperModel", FakeModel)
    monkeypatch.setattr(module, "_load_cuda", lambda: None)
    FakeModel.made = []
    (tmp_path / "model.bin").write_bytes(b"model")
    return Config(port=1, whisper_model=str(tmp_path), language="nl")


def test_transcribe(config: Config) -> None:
    async def test() -> None:
        whisper = Whisper(config)
        utterance = Utterance(SAMPLE_RATE, np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
        with pytest.raises(RuntimeError):
            await whisper.transcribe(utterance, is_draft=False)
        await whisper.load(1)
        (model,) = FakeModel.made
        assert (model.path, model.options["device"], model.options["device_index"]) == (config.whisper_model, "cuda", 1)
        for is_draft in (True, False):
            texts = await whisper.transcribe(utterance, is_draft=is_draft)
            assert texts == [Text(start=SAMPLE_RATE * 3 // 2, end=SAMPLE_RATE * 3, text="Hello")]
            assert model.calls[-1]["language"] == "nl" and model.calls[-1]["beam_size"] == (1 if is_draft else 5)

        # Moving it to the RAM and back keeps the same one
        await whisper.to_ram()
        with pytest.raises(RuntimeError):
            await whisper.transcribe(utterance, is_draft=False)
        await whisper.load(1)
        assert await whisper.transcribe(utterance, is_draft=False) and len(FakeModel.made) == 1

        # The processor can't use float16
        await whisper.load(None)
        assert (FakeModel.made[-1].options["device"], FakeModel.made[-1].options["compute_type"]) == ("cpu", "int8")

    asyncio.run(asyncio.wait_for(test(), 20))


def test_no_model(config: Config, tmp_path: Path) -> None:
    (tmp_path / "model.bin").unlink()
    with pytest.raises(OSError, match="There is no model"):
        Whisper(config)
