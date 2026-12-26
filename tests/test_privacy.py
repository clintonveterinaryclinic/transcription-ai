import subprocess
import sys

import pytest

from transcription_ai.config import Config
from transcription_ai.whisper import Whisper


def test_no_telemetry() -> None:
    # The library is only silent if this is set before it's imported, so look from there
    code = """
import os, sys
class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == "onnxruntime":
            print(os.environ.get("ORT_DISABLE_TELEMETRY"))
sys.meta_path.insert(0, Finder())
import transcription_ai.whisper
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONPATH": "src"})
    assert result.stdout.split() == ["1"]


def test_missing_model_is_not_downloaded() -> None:
    with pytest.raises(OSError, match="There is no model in tiny"):
        Whisper(Config(port=1, whisper_model="tiny", whisper_device="cpu"))
