"""Decides which model is where. There are up to three: Whisper, the LLM, and the one for
decisions. Each of them can be on any graphics card, and all of them can run on the processor
if there is no other way. Whisper can also wait in the RAM, and is back in about a second.

Transcribing goes before everything. If Whisper needs memory, the others are stopped, also in
the middle of a request. If there is room for everything, nothing ever moves.

Never log what is said or asked here, only what moves where, and why."""

import asyncio
import enum
import logging
import time
from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Protocol

from .cards import Card
from .llama import StartError
from .speech import Utterance
from .whisper import Text

logger = logging.getLogger(__name__)

# How long a model has to be unused before another one can have its memory, in seconds. The
# same work often has another request.
_LINGER = 1
# How long to wait for a model that is always used, before it doesn't get new requests
_PATIENCE = 20
# How long to leave a card or a model alone that doesn't work
_AVOID = 60
# How often to look again if a model waits. Nothing tells us when another program stops
# using memory.
_LOOK_AGAIN = 0.25
# The same, if a model has to use the processor
_LOOK_FOR_CARD = 2

# What Whisper needs while it's transcribing, besides what it has after loading, in MiB. It was
# at most 416 with real speech.
_WHISPER_WORK = 450
# The same, after that wasn't enough once. If a text looks wrong it tries again in another way,
# which needs up to 1312.
_WHISPER_RETRY = 1350

# How often something can go wrong in a row before giving up
_MAX_FAILURES = 3


class Kind(enum.Enum):
    LLM = "the LLM"
    DECISION = "the decision model"


class SchedulerError(Exception):
    """Never has text of someone in it"""


class ModelUnavailable(SchedulerError):
    """There is no such model, or it doesn't work"""


class Preempted(SchedulerError):
    """The model was stopped during the request. Ask again."""


class CardReader(Protocol):
    def read(self) -> list[Card]: ...


class Whisper(Protocol):
    def estimate(self) -> int: ...
    async def load(self, card: int | None) -> None: ...
    async def to_ram(self) -> None: ...
    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]: ...


class Program(Protocol):
    url: str

    async def estimate(self, card: str) -> int: ...
    async def start(self, card: str | None) -> None: ...
    async def stop(self) -> None: ...
    async def wait(self) -> None: ...


class _State(enum.Enum):
    # Whisper is in the RAM then, if it was loaded before
    OFF = enum.auto()
    LOADING = enum.auto()
    READY = enum.auto()
    LEAVING = enum.auto()


@dataclass(eq=False)
class _Model:
    name: str
    # On a card, in MiB. An estimate until it was loaded once.
    need: int = 0
    state: _State = _State.OFF
    # UUID of the card, None is the processor. The last one if it's off.
    card: str | None = None
    # What was free on the card before it started loading
    free_before: int = 0
    # Goes up when it's loaded or stopped, so it's easy to see if it's still the same one
    run: int = 0
    # Open requests, or streams for Whisper
    uses: int = 0
    last_used: float = 0
    # In a row
    failures: int = 0
    # Cards that it didn't work on, and until when to avoid them
    avoid: dict[str, float] = field(default_factory=dict)
    broken_until: float = 0

    def is_on(self, card: str) -> bool:
        return self.card == card and self.state is not _State.OFF


@dataclass(eq=False, kw_only=True)
class _Llama(_Model):
    program: Program
    # Since when each request waits
    waiting: list[float] = field(default_factory=list)
    # Load it when there is room, even if nobody asked yet
    is_wanted: bool = True
    # Runs as long as the program does
    task: asyncio.Task[None] | None = None


class Scheduler:
    def __init__(
        self,
        cards: CardReader,
        whisper: Whisper,
        programs: Mapping[Kind, Program],
        *,
        whisper_cards: list[str],
        margin: int = 0,
        keep: float = 15,
    ) -> None:
        """
        :param programs: Only the ones that there are
        :param whisper_cards: UUIDs, in the order that CUDA has them. Empty if Whisper should
            only use the processor.
        :param margin: How much to leave free on every card, in MiB
        :param keep: How long Whisper stays after the last stream if something else needs the room
        """
        self._reader = cards
        self._program = whisper
        self._whisper = _Model("Whisper")
        self._whisper_work = _WHISPER_WORK
        self._llamas = {kind: _Llama(kind.value, program=program) for kind, program in programs.items()}
        self._whisper_cards = whisper_cards
        self._margin = margin
        self._keep = keep
        self._cards: dict[str, Card] = {}
        # Replaced every time that something changed
        self._news = asyncio.Event()
        self._wake = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        """Returns when Whisper is ready. Raises RuntimeError if it can't be loaded."""
        await self._read()
        for card in self._cards.values():
            logger.info("Found %s with %d of %d MiB free, %s", card.name, card.free, card.total, card.uuid)
        if not self._cards:
            logger.warning("Found no graphics card, so everything is slow")
        self._whisper.need = self._program.estimate()
        for llama in self._llamas.values():
            if self._cards:
                llama.need = await llama.program.estimate(next(iter(self._cards)))
        self._do(self._run())
        with self.stream():
            await self._whisper_ready()

    async def close(self) -> None:
        """Stops everything that it started"""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(llama.program.stop() for llama in self._llamas.values()))

    # --- Using the models ---

    def has(self, kind: Kind) -> bool:
        return kind in self._llamas

    @asynccontextmanager
    async def use(self, kind: Kind) -> AsyncIterator[str]:
        """Gives the URL of llama.cpp with this model, and waits until there is one. If the
        block fails because the model had to make room, or crashed, this raises Preempted. Then
        do the work again with a new use()."""
        llama = self._llamas.get(kind)
        if llama is None:
            raise ModelUnavailable(f"{kind.value} isn't set up")
        await self._wait_for(llama)
        run = llama.run
        try:
            yield llama.program.url
            if llama.run == run:
                llama.failures = 0
        except Exception as error:
            if llama.run == run:
                # If it crashed, the request fails a bit before we know why
                await self._wait_for_crash(llama)
            if llama.run != run:
                raise Preempted(f"{kind.value} was stopped") from error
            raise
        finally:
            # It's 0 already if it was stopped
            if llama.run == run:
                llama.uses -= 1
                llama.last_used = time.monotonic()
                self._tell()

    @contextmanager
    def stream(self) -> Iterator[None]:
        """While this is open, Whisper stays loaded or gets loaded"""
        self._whisper.uses += 1
        self._tell()
        try:
            yield
        finally:
            self._whisper.uses -= 1
            self._whisper.last_used = time.monotonic()
            self._tell()

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]:
        """Like Whisper does, but waits for it, and tries again if something goes wrong. Only
        in a stream()."""
        whisper = self._whisper
        while True:
            await self._whisper_ready()
            run = whisper.run
            try:
                texts = await self._program.transcribe(utterance, is_draft=is_draft)
            except (RuntimeError, MemoryError) as error:
                # Otherwise it was only moving, or another stream had the same problem
                if whisper.run == run:
                    self._whisper_failed(error)
            else:
                whisper.failures = 0
                return texts

    async def _whisper_ready(self) -> None:
        while self._whisper.state is not _State.READY:
            if self._whisper.broken_until > time.monotonic():
                raise RuntimeError("Whisper doesn't work anywhere")
            await self._news.wait()

    async def _wait_for(self, llama: _Llama) -> None:
        """Until it can be used, and counts it"""
        since = time.monotonic()
        llama.waiting.append(since)
        self._tell()
        try:
            while llama.state is not _State.READY or self._is_draining(llama, since):
                if llama.broken_until > time.monotonic():
                    raise ModelUnavailable(f"{llama.name} doesn't work right now")
                await self._news.wait()
            llama.uses += 1
        finally:
            llama.waiting.remove(since)
            self._tell()

    async def _wait_for_crash(self, llama: _Llama) -> None:
        run = llama.run
        try:
            async with asyncio.timeout(0.3):
                while llama.run == run:
                    await self._news.wait()
        except TimeoutError:
            pass

    def _is_draining(self, llama: _Llama, since: float) -> bool:
        """If it doesn't get requests that came after this time, because another model waited
        long enough for its memory"""
        return any(
            other is not llama
            and other.state is _State.OFF
            and other.waiting
            and other.waiting[0] < since
            and time.monotonic() - other.waiting[0] > _PATIENCE
            for other in self._llamas.values()
        )

    # --- Deciding ---

    def _tell(self) -> None:
        """Something changed"""
        self._news.set()
        self._news = asyncio.Event()
        self._wake.set()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                await self._read()
                self._place_whisper()
                self._place_llamas()
            except Exception:
                # Transcribing has to go on
                logger.exception("Problem in the scheduler")
            try:
                async with asyncio.timeout(self._look_again()):
                    await self._wake.wait()
            except TimeoutError:
                # Some of them wait for a time
                self._tell()

    async def _read(self) -> None:
        self._cards = {card.uuid: card for card in await asyncio.to_thread(self._reader.read)}

    def _look_again(self) -> float | None:
        """When to decide again, if nothing happens until then"""
        whisper, llamas = self._whisper, self._llamas.values()
        if (whisper.uses and whisper.state is not _State.READY) or any(llama.waiting for llama in llamas):
            return _LOOK_AGAIN
        if (whisper.uses and whisper.card is None and self._whisper_cards) or (
            self._cards and any(llama.state is _State.READY and llama.card is None for llama in llamas)
        ):
            return _LOOK_FOR_CARD
        return None

    def _on(self, card: Card) -> list[_Llama]:
        return [llama for llama in self._llamas.values() if llama.is_on(card.uuid)]

    def _free(self, card: Card) -> int:
        """What is left when everything that is loading right now is done, and Whisper is
        transcribing"""
        loading = [m for m in (self._whisper, *self._on(card)) if m.is_on(card.uuid) and m.state is _State.LOADING]
        left = min([card.free, *(model.free_before - model.need for model in loading)])
        # It doesn't use this yet if nobody is talking
        is_ready = self._whisper.is_on(card.uuid) and self._whisper.state is _State.READY
        return left - self._whisper_work if is_ready else left

    def _usable(self, model: _Model) -> list[Card]:
        now = time.monotonic()
        return [card for card in self._cards.values() if model.avoid.get(card.uuid, 0) <= now]

    def _place_whisper(self) -> None:
        whisper = self._whisper
        if not whisper.uses or whisper.state in (_State.LOADING, _State.LEAVING):
            return
        if whisper.state is _State.READY and (whisper.card is not None or not self._whisper_cards):
            return
        if whisper.broken_until > time.monotonic():
            return

        def without_others(card: Card) -> int:
            others = self._on(card)
            loading = [llama.free_before for llama in others if llama.state is _State.LOADING]
            return max([card.free, *loading]) + sum(o.need for o in others if o.state is not _State.LOADING)

        # Where it was before is the fastest, because its weights only have to go there from
        # the RAM. After that the one with the most room.
        cards = sorted(
            (card for card in self._usable(whisper) if card.uuid in self._whisper_cards),
            key=lambda card: (card.uuid != whisper.card, -without_others(card)),
        )
        for card in cards:
            if self._free(card) >= whisper.need:
                self._load_whisper(card)
                return
            others = self._on(card)
            if any(llama.state is _State.LEAVING for llama in others):
                # Its memory is on the way
                return
            if others and without_others(card) >= whisper.need:
                # Only one if that is enough, and one that nobody uses if possible
                missing = whisper.need - self._free(card)
                stopping = min(others, key=lambda llama: (llama.need < missing, llama.uses > 0, llama.last_used))
                self._stop(stopping, "Whisper needs the room")
                return
        if whisper.state is not _State.READY:
            self._load_whisper(None)

    def _place_llamas(self) -> None:
        now = time.monotonic()
        llamas = self._llamas.values()
        # One after the other, so it's known how much memory each of them takes
        if any(llama.state in (_State.LOADING, _State.LEAVING) for llama in llamas):
            return
        if self._whisper.state is _State.LEAVING:
            return

        can_whisper_leave = (
            self._whisper.state is _State.READY
            and not self._whisper.uses
            and now - self._whisper.last_used >= self._keep
        )
        for llama in llamas:
            # There was no room for it before
            if llama.state is _State.READY and llama.card is None and not llama.uses:
                if self._find(llama):
                    self._stop(llama, "there is room on a graphics card")
                    llama.is_wanted = True
                    return
                if can_whisper_leave and self._find(llama, self._whisper):
                    self._to_ram(f"{llama.name} needs the room")
                    return

        for llama in sorted(llamas, key=lambda llama: min(llama.waiting, default=now)):
            if llama.state is not _State.OFF or llama.broken_until > now or not (llama.waiting or llama.is_wanted):
                continue
            if card := self._find(llama):
                self._start(llama, card)
                return
            if not llama.waiting and self._cards:
                # Nobody needs it yet, so nothing has to leave for it
                continue
            others = [other for other in llamas if other is not llama]
            idle: list[_Model] = [other for other in others if not other.uses and now - other.last_used >= _LINGER]
            if can_whisper_leave:
                # The first choice, because it's back the fastest
                idle.insert(0, self._whisper)
            # Only one if that is enough
            for leaving in (*([model] for model in idle), idle):
                if card := self._find(llama, *leaving):
                    for model in leaving:
                        if model is self._whisper and model.is_on(card.uuid):
                            self._to_ram(f"{llama.name} needs the room")
                        elif isinstance(model, _Llama) and model.is_on(card.uuid):
                            self._stop(model, f"{llama.name} needs the room")
                    return
            # Otherwise there is going to be room when the others are done
            if not self._find(llama, *others, *([] if self._whisper.uses else [self._whisper])):
                self._start(llama, None)
                return

    def _find(self, llama: _Llama, *leaving: _Model) -> Card | None:
        """A card with enough room, if these weren't there"""

        def free(card: Card) -> int:
            gone = sum(m.need for m in leaving if m.is_on(card.uuid) and m.state is _State.READY)
            return self._free(card) + gone - self._margin

        cards = [card for card in self._usable(llama) if free(card) >= llama.need]
        # Not next to Whisper if possible, so they don't slow each other down
        return min(cards, key=lambda card: (self._whisper.is_on(card.uuid), -free(card)), default=None)

    # --- Moving ---

    def _do(self, work: Coroutine[None, None, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _name(self, card: str | None) -> str:
        if card is None:
            return "the processor"
        return self._cards[card].name if card in self._cards else card

    async def _measure(self, model: _Model, extra: int = 0) -> None:
        """Finds out how much memory it really needs, after loading it

        :param extra: What it needs later, and doesn't use yet
        """
        if model.card is None:
            return
        cards = {card.uuid: card for card in await asyncio.to_thread(self._reader.read)}
        if model.card not in cards:
            return
        used = model.free_before - cards[model.card].free
        # Otherwise another program did something at the same time
        if model.need // 3 <= used <= model.need * 3 // 2:
            model.need = used + extra
        elif used < model.need // 10:
            logger.warning("%s doesn't seem to use %s", model.name, self._name(model.card))

    def _load_whisper(self, card: Card | None) -> None:
        whisper = self._whisper
        is_back = card is not None and whisper.card == card.uuid
        whisper.state = _State.LOADING
        whisper.card = card and card.uuid
        whisper.free_before = card.free if card else 0
        whisper.run += 1
        self._do(self._loading_whisper(is_back, self._moves(whisper)))

    async def _loading_whisper(self, is_back: bool, before: list[int] | None) -> None:
        """
        :param before: See _moves, from when its free_before was read
        """
        whisper = self._whisper
        name = self._name(whisper.card)
        logger.info("Loading Whisper on %s, a stream is open", name)
        started = time.monotonic()
        try:
            await self._program.load(None if whisper.card is None else self._whisper_cards.index(whisper.card))
        except Exception as error:
            self._whisper_failed(error)
            return
        # It's a bit less when it comes back from the RAM
        if not is_back and before is not None and before == self._moves(whisper):
            await self._measure(whisper, self._whisper_work)
        whisper.state = _State.READY
        logger.info("Loaded Whisper on %s in %.1f s, it needs %d MiB", name, time.monotonic() - started, whisper.need)
        self._tell()

    def _moves(self, model: _Model) -> list[int] | None:
        """Changes if another model moves, because its memory would be measured too. None if one
        is moving right now."""
        others = [other for other in (self._whisper, *self._llamas.values()) if other is not model]
        if any(other.state in (_State.LOADING, _State.LEAVING) for other in others):
            return None
        return [other.run for other in others]

    def _whisper_failed(self, error: Exception) -> None:
        """It's loaded again somewhere else, or on the same card with more room"""
        whisper = self._whisper
        logger.error("Problem with Whisper on %s: %s", self._name(whisper.card), error)
        whisper.failures += 1
        whisper.run += 1
        whisper.state = _State.OFF
        if whisper.card is None:
            whisper.broken_until = time.monotonic() + 5
        elif whisper.failures > 1:
            whisper.avoid[whisper.card] = time.monotonic() + _AVOID
        elif "out of memory" in str(error).lower():
            # Only once, or it would never fit anywhere after a while
            whisper.need += _WHISPER_RETRY - self._whisper_work
            self._whisper_work = _WHISPER_RETRY
        self._tell()

    def _to_ram(self, why: str) -> None:
        logger.info("Moving Whisper from %s to the RAM, %s", self._name(self._whisper.card), why)
        self._whisper.state = _State.LEAVING
        self._whisper.run += 1
        self._do(self._moving_to_ram())

    async def _moving_to_ram(self) -> None:
        try:
            await self._program.to_ram()
        except Exception as error:
            logger.error("Problem moving Whisper to the RAM: %s", error)
        self._whisper.state = _State.OFF
        self._tell()

    def _start(self, llama: _Llama, card: Card | None) -> None:
        llama.state = _State.LOADING
        llama.card = card and card.uuid
        llama.free_before = card.free if card else 0
        llama.run += 1
        llama.is_wanted = False
        llama.task = self._do(self._running(llama, self._moves(llama)))

    async def _running(self, llama: _Llama, before: list[int] | None) -> None:
        """From loading it until it crashes. Canceled if it has to stop.

        :param before: See _moves, from when its free_before was read
        """
        name = self._name(llama.card)
        logger.info("Loading %s on %s, %d requests wait for it", llama.name, name, len(llama.waiting))
        started = time.monotonic()
        try:
            await llama.program.start(llama.card)
        except (StartError, OSError) as error:
            logger.error("Unable to load %s on %s: %s", llama.name, name, error)
            if llama.card is not None:
                llama.avoid[llama.card] = time.monotonic() + _AVOID
            self._failed(llama)
            return
        if before is not None and before == self._moves(llama):
            await self._measure(llama)
        llama.state = _State.READY
        llama.last_used = time.monotonic()
        logger.info("Loaded %s on %s in %.1f s, it needs %d MiB", llama.name, name, time.monotonic() - started, llama.need)
        self._tell()
        await llama.program.wait()
        logger.error("%s crashed on %s", llama.name, name)
        self._failed(llama)

    def _failed(self, llama: _Llama) -> None:
        llama.failures += 1
        llama.run += 1
        llama.uses = 0
        llama.state = _State.OFF
        if llama.failures >= _MAX_FAILURES:
            logger.error("Leaving %s alone for %d s", llama.name, _AVOID)
            llama.failures = 0
            llama.broken_until = time.monotonic() + _AVOID
        self._tell()

    def _stop(self, llama: _Llama, why: str) -> None:
        logger.info("Stopping %s on %s with %d requests, %s", llama.name, self._name(llama.card), llama.uses, why)
        llama.state = _State.LEAVING
        llama.run += 1
        llama.uses = 0
        self._do(self._stopping(llama))

    async def _stopping(self, llama: _Llama) -> None:
        if llama.task is not None:
            llama.task.cancel()
            await asyncio.wait([llama.task])
        await llama.program.stop()
        llama.state = _State.OFF
        self._tell()
