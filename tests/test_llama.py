"""Starting and stopping llama.cpp, with a small program that only looks like it"""

import asyncio
import os
import sys
from pathlib import Path

import httpx2
import pytest

from transcription_ai.llama import LlamaServer, StartError, _libraries

SERVER = f"""#!{sys.executable}
import http.server, json, os, sys
print("loading")
if "--broken" in sys.argv:
    sys.exit("not enough memory")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps([sys.argv[1:], os.environ["CUDA_VISIBLE_DEVICES"], os.getpid(), "LLAMA_ARG_X" in os.environ])
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())
    def log_message(self, *args):
        print("secret " * 10000)
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""
FIT = f"""#!{sys.executable}
import sys
assert "--cache-ram" not in sys.argv and "--kv-unified" not in sys.argv
size = sys.argv[sys.argv.index("--ubatch-size") + 1] if "--ubatch-size" in sys.argv else 513
print(f"CUDA0 2603 612 {{size}} \\nHost 497 0 28 ")
"""


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name, code in {"llama-server": SERVER, "llama-fit-params": FIT}.items():
        (tmp_path / name).write_text(code)
        (tmp_path / name).chmod(0o755)
    (tmp_path / "model.gguf").write_bytes(bytes(4 * 1024 * 1024))
    return tmp_path


def make(folder: Path, *args: str) -> LlamaServer:
    return LlamaServer(str(folder / "llama-server"), str(folder / "model.gguf"), ["--ctx-size", "8192", "--kv-unified"], ["--cache-ram", "1", *args])


def test_start_and_stop(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_ARG_X", "1")

    async def test() -> None:
        llama = make(folder)
        for card in ("GPU-1", None):
            await llama.start(card)
            # More than what fits in a pipe, and it can't stop because of that
            async with httpx2.AsyncClient() as client:
                for _ in range(5):
                    args, visible, pid, is_changed = (await client.get(llama.url)).json()
            assert visible == (card or "") and not is_changed
            assert ("none" in args) == (card is None) and "8192" in args
            assert not llama._lines
            waiting = asyncio.create_task(llama.wait())
            await llama.stop()
            await waiting
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        await llama.stop()

    asyncio.run(test())


def test_problems(folder: Path) -> None:
    async def test() -> None:
        llama = make(folder, "--broken")
        with pytest.raises(StartError, match="stopped with 1(.|\n)*not enough memory"):
            await llama.start(None)
        # It can be stopped at any time
        llama = make(folder)
        for seconds in (0, 0.001, 0.01, 0.05):
            starting = asyncio.create_task(llama.start(None))
            await asyncio.sleep(seconds)
            starting.cancel()
            await asyncio.wait([starting])
            assert llama._process is None or llama._process.returncode is not None

    asyncio.run(test())
    with pytest.raises(OSError, match="no program"):
        LlamaServer("nothing", str(folder / "model.gguf"), [], [])
    with pytest.raises(OSError, match="no model"):
        LlamaServer(str(folder / "llama-server"), "nothing", [], [])


def test_estimate(folder: Path) -> None:
    assert asyncio.run(make(folder).estimate("GPU-1")) == 2603 + 612 + 513 + 250
    (folder / "llama-fit-params").unlink()
    assert asyncio.run(make(folder).estimate("GPU-1")) == 6 + 250


def test_estimate_of_a_model_that_never_writes(folder: Path) -> None:
    size = ["--ubatch-size", "4096"]
    for args, counted in (([], 4096), (["--embeddings"], 512)):
        llama = LlamaServer(str(folder / "llama-server"), str(folder / "model.gguf"), size, args)
        assert asyncio.run(llama.estimate("GPU-1")) == 2603 + 612 + counted + 250
    # It still starts with the real one
    assert size == ["--ubatch-size", "4096"]


def test_libraries_of_built_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/service")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/system")
    assert _libraries().split(":")[0] == "/service"
    # llama.cpp can't use the libraries of the service then
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert _libraries().split(":")[0] == "/system"
    monkeypatch.delenv("LD_LIBRARY_PATH_ORIG")
    assert "/service" not in _libraries()
