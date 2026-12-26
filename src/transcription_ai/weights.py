"""Keeps the files of the models in the RAM, so loading one again never needs the disk

The operating system already does that as long as nothing else needs the RAM. This makes sure
of it. llama.cpp uses the same memory, so it's only in there once."""

import ctypes
import logging
import mmap
import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024

# How much RAM has to be left for everything else, in MiB. Whisper needs some of it when it
# makes room on a graphics card.
_LEAVE_FREE = 3072

# They are locked as long as these exist
_locked: list[mmap.mmap] = []


def lock_later(paths: Sequence[str]) -> threading.Thread:
    """Locks them one after the other, without waiting for it. Everything also works if it
    isn't possible, so that's only in the log."""
    # A daemon, so stopping the service doesn't wait for the disk
    thread = threading.Thread(target=lambda: [_try_to_lock(path) for path in paths], name="weights", daemon=True)
    thread.start()
    return thread


def _try_to_lock(path: str) -> None:
    name = Path(path).name
    try:
        size = lock(path)
    except (OSError, ValueError) as error:
        logger.warning("Unable to keep %s in the RAM, so loading it again can be slow: %s", name, error)
    else:
        logger.info("Keeping %s in the RAM, %d MiB", name, size // _MIB)


def lock(path: str) -> int:
    """Reads all of it, and returns how many bytes that is. Raises OSError if it isn't
    possible."""
    size = os.stat(path).st_size
    if (free := _available()) < size // _MIB + _LEAVE_FREE:
        raise OSError(f"Only {free} MiB of the RAM is free, and {_LEAVE_FREE} MiB has to be left")
    with open(path, "rb") as file:
        # Read only, otherwise this would make a copy
        mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    # Only to get the address, and it can't be closed while this exists
    address = np.frombuffer(mapped, np.uint8).ctypes.data
    if _mlock(address, size):
        error = ctypes.get_errno()
        mapped.close()
        raise OSError(error, f"{os.strerror(error)}. Check the limit for locked memory (ulimit -l)")
    _locked.append(mapped)
    return size


def _mlock(address: int, size: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    return libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size))


def _available() -> int:
    """How much RAM programs can still get, in MiB. Files that are only in there because there
    was room count as free."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise OSError("Unable to find out how much RAM is free")
