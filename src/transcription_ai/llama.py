"""Starts and stops llama.cpp. Every model has its own program, so it can be stopped at
any time, and nothing of it stays in the memory of the graphics card."""

import asyncio
import logging
import os
import shutil
import socket
import sys
from collections import deque
from importlib.metadata import PackageNotFoundError, files
from pathlib import Path

import httpx2

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024

# Loading from a slow disk can take minutes
_START_TIMEOUT = 300

# What the driver needs besides the model, in MiB
_OVERHEAD = 250


class StartError(Exception):
    """It stopped while it was loading"""


def _libraries() -> str:
    """Where the CUDA libraries from pip are. llama.cpp can't find them otherwise."""
    # If this is the built version, LD_LIBRARY_PATH is changed to the libraries of this
    # service, which aren't for llama.cpp
    before = "LD_LIBRARY_PATH_ORIG" if getattr(sys, "frozen", False) else "LD_LIBRARY_PATH"
    folders = [folder] if (folder := os.environ.get(before)) else []
    for package in ("nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"):
        try:
            found = {str(Path(file.locate()).parent) for file in files(package) or () if ".so" in file.name}
        except PackageNotFoundError:
            continue
        folders += sorted(found)
    return ":".join(folders)


class LlamaServer:
    """One model. It's either stopped, or runs on one graphics card or the processor."""

    def __init__(self, program: str, model: str, size: list[str], args: list[str]) -> None:
        """
        :param program: llama-server
        :param size: The arguments that change how much memory it needs
        :param args: The other ones, besides the model, where it runs, and the port
        """
        path = shutil.which(program)
        if path is None:
            raise OSError(f"There is no program {program}")
        if not Path(model).is_file():
            raise OSError(f"There is no model {model}. Run: python tool/download_model.py")
        self._program = path
        self._model = model
        self._size = size
        self._args = args
        self._process: asyncio.subprocess.Process | None = None
        # The last lines, only from before it can get requests
        self._lines: deque[str] = deque(maxlen=15)
        self.url = ""

    async def estimate(self, card: str) -> int:
        """How much memory it needs on a card in MiB, without loading it"""
        tool = Path(self._program).with_name("llama-fit-params")
        if tool.is_file():
            # Doesn't know this one, and it doesn't change how much it needs
            size = [argument for argument in self._size if argument != "--kv-unified"]
            if "--embeddings" in self._args and "--ubatch-size" in size:
                # It thinks that the model writes text, and counts the odds of every word for
                # every token that it reads at once. That's 4 GB with 4096, and never used.
                size[size.index("--ubatch-size") + 1] = "512"
            command = [str(tool), "--model", self._model, *size, "--n-gpu-layers", "all", "--fit-print", "on"]
            try:
                async with asyncio.timeout(30):
                    process = await asyncio.create_subprocess_exec(
                        *command, env=_env(card), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
                    )
                    try:
                        output, _ = await process.communicate()
                    finally:
                        if process.returncode is None:
                            process.kill()
                # Lines like "CUDA0 2603 612 513", for the model, context, and calculating
                lines = [line.split() for line in output.decode().splitlines()]
                on_card = [sum(map(int, line[1:4])) for line in lines if len(line) == 4 and line[0] != "Host"]
                if on_card:
                    return sum(on_card) + _OVERHEAD
            except (OSError, TimeoutError, ValueError):
                pass
        logger.warning("Unable to ask llama.cpp how much memory %s needs, so it's a guess", Path(self._model).name)
        return Path(self._model).stat().st_size * 3 // 2 // _MIB + _OVERHEAD

    async def start(self, card: str | None) -> None:
        """Returns when it's ready for requests.

        :param card: UUID of the graphics card, None for the processor
        """
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self._lines = deque(maxlen=15)
        place = ["--device", "none"] if card is None else ["--n-gpu-layers", "all"]
        self._process = process = await asyncio.create_subprocess_exec(
            # Stops with us, also if we crash. And transcribing gets the processor first.
            *("setpriv", "--pdeathsig", "KILL", "nice", "-n", "10"),
            *(self._program, "--model", self._model, "--host", "127.0.0.1", "--port", str(port)),
            *self._size,
            *self._args,
            *place,
            env=_env(card),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output = asyncio.create_task(self._read(process))
        self.url = f"http://127.0.0.1:{port}"
        is_ready = False
        try:
            async with asyncio.timeout(_START_TIMEOUT), httpx2.AsyncClient(trust_env=False) as client:
                while process.returncode is None:
                    try:
                        is_ready = (await client.get(f"{self.url}/health")).status_code == 200
                    except httpx2.HTTPError:
                        pass
                    if is_ready:
                        # From now on there could be text of someone in it
                        self._lines = deque(maxlen=0)
                        return
                    await asyncio.sleep(0.05)
            await output
            raise StartError(f"It stopped with {process.returncode}\n" + "\n".join(self._lines))
        except TimeoutError:
            raise StartError("It took too long") from None
        finally:
            # Also if this is canceled
            if not is_ready:
                await self.stop()

    async def stop(self) -> None:
        """Right away, also in the middle of a request. Returns when its memory is free."""
        if self._process is not None:
            if self._process.returncode is None:
                self._process.kill()
            await self._process.wait()

    async def wait(self) -> None:
        """Until it isn't running anymore"""
        if self._process is not None:
            await self._process.wait()

    async def _read(self, process: asyncio.subprocess.Process) -> None:
        # Has to be read, or it stops when the pipe is full
        while line := await process.stdout.read(4096):
            self._lines.extend(line.decode(errors="replace").splitlines())


def _env(card: str | None) -> dict[str, str]:
    # LLAMA_ARG_ in the environment would change what it does
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_")}
    return env | {"CUDA_VISIBLE_DEVICES": card or "", "LD_LIBRARY_PATH": _libraries()}
