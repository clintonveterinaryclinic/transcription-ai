"""The graphics cards of this computer, and how much of their memory is free"""

import logging
from collections.abc import Collection
from dataclasses import dataclass

import pynvml

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024


@dataclass(frozen=True)
class Card:
    # Stays the same after a restart, or when another card is added
    uuid: str
    name: str
    # In MiB. What other programs use isn't free either.
    total: int
    free: int


class Cards:
    """The NVIDIA cards, through the library of their driver"""

    def __init__(self, exclude: Collection[str] = ()) -> None:
        """
        :param exclude: Cards to leave alone, with their number or UUID from nvidia-smi -L
        """
        self._exclude = frozenset(exclude)
        self._is_ready = False
        self._lost: set[int] = set()

    def read(self) -> list[Card]:
        """All of them that work right now. Empty without a card or driver."""
        try:
            if not self._is_ready:
                pynvml.nvmlInit()
                self._is_ready = True
            count = pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError:
            return []
        cards = []
        for number in range(count):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(number)
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                if self._exclude & {str(number), uuid}:
                    continue
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                cards.append(Card(uuid, pynvml.nvmlDeviceGetName(handle), memory.total // _MIB, memory.free // _MIB))
                self._lost.discard(number)
            except pynvml.NVMLError as error:
                if number not in self._lost:
                    logger.error("Unable to use graphics card %d: %s", number, error)
                    self._lost.add(number)
        return cards
