import errno
import logging
import mmap
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from transcription_ai import weights

SIZE = 2 * mmap.PAGESIZE + 1


@pytest.fixture
def model(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"x" * SIZE)
    yield path
    while weights._locked:
        weights._locked.pop().close()


def _locked_kib() -> int:
    return int(re.search(r"VmLck:\s+(\d+)", Path("/proc/self/status").read_text())[1])


def test_lock(model: Path, caplog: pytest.LogCaptureFixture) -> None:
    before = _locked_kib()
    with caplog.at_level(logging.INFO):
        weights.lock_later([str(model)]).join(10)
    assert "Keeping model.gguf" in caplog.text
    # Whole pages
    assert _locked_kib() - before == 3 * mmap.PAGESIZE // 1024


def test_not_allowed(model: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def refuse(address: int, size: int) -> int:
        weights.ctypes.set_errno(errno.ENOMEM)
        return -1

    monkeypatch.setattr(weights, "_mlock", refuse)
    # The second one is still tried
    weights.lock_later([str(model), str(model.with_name("gone.gguf"))]).join(10)
    assert "ulimit -l" in caplog.text and "Unable to keep gone.gguf" in caplog.text
    assert not weights._locked


def test_not_enough_ram(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weights, "_available", lambda: weights._LEAVE_FREE - 1)
    with pytest.raises(OSError, match="has to be left"):
        weights.lock(str(model))
    assert not weights._locked
