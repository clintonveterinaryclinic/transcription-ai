"""The scheduler with cards and models that only exist as numbers"""

import asyncio
import random
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import numpy as np
import pytest

from transcription_ai import scheduler as module
from transcription_ai.cards import Card
from transcription_ai.llama import StartError
from transcription_ai.scheduler import Kind, ModelUnavailable, Preempted, Scheduler
from transcription_ai.speech import Utterance
from transcription_ai.whisper import Text

LLM, DECISION = Kind.LLM, Kind.DECISION
SAID = Utterance(0, np.zeros(1600, dtype=np.float32))


class FakeCards:
    def __init__(self, **total: int) -> None:
        self.total = total
        # What uses how much on which card
        self.used: dict[object, tuple[str, int]] = {}

    def free(self, card: str) -> int:
        return self.total[card] - sum(size for other, size in self.used.values() if other == card)

    def read(self) -> list[Card]:
        return [Card(card, card, total, self.free(card)) for card, total in self.total.items()]

    def take(self, user: object, card: str | None, size: int) -> None:
        if card is not None:
            if card not in self.total or self.free(card) < size:
                raise RuntimeError("CUDA out of memory")
            self.used[user] = card, size


class FakeWhisper:
    need = 1700
    # Besides that, while it's transcribing
    work = 416

    def __init__(self, cards: FakeCards) -> None:
        self.cards = cards
        self.names = list(cards.total)
        # Where it was loaded, and ram
        self.moves: list[str | None] = []
        self.can_load = asyncio.Event()
        self.can_load.set()
        self.works_on_cpu = True
        self.error: Exception | None = None

    def estimate(self) -> int:
        return 2000

    @property
    def card(self) -> str | None:
        return self.moves[-1]

    async def load(self, card: int | None) -> None:
        await self.can_load.wait()
        self.cards.used.pop(self, None)
        if card is None and not self.works_on_cpu:
            raise RuntimeError("no")
        name = None if card is None else self.names[card]
        self.cards.take(self, name, self.need)
        self.moves.append(name)

    async def to_ram(self) -> None:
        self.cards.used.pop(self, None)
        self.moves.append("ram")

    async def transcribe(self, utterance: Utterance, *, is_draft: bool) -> list[Text]:
        assert self.card != "ram"
        if self.error is not None:
            error, self.error = self.error, None
            self.cards.used.pop(self, None)
            raise error
        card = self.cards.used[self][0] if self in self.cards.used else None
        if card in self.cards.total and self.cards.free(card) < self.work:
            self.cards.used.pop(self)
            raise RuntimeError("CUDA out of memory")
        return [Text(0, 1, "text")]


class FakeProgram:
    def __init__(self, cards: FakeCards, need: int) -> None:
        self.cards = cards
        self.need = need
        self.starts: list[str | None] = []
        self.can_start = asyncio.Event()
        self.can_start.set()
        self.is_broken = False
        self.ended = asyncio.Event()
        self.ended.set()
        self.url = ""

    async def estimate(self, card: str) -> int:
        return self.need + 100

    async def start(self, card: str | None) -> None:
        self.starts.append(card)
        self.ended = asyncio.Event()
        try:
            self.cards.take(self, card, self.need)
            await self.can_start.wait()
            if self.is_broken:
                raise RuntimeError
        except BaseException as error:
            self.crash()
            raise StartError("no") if isinstance(error, RuntimeError) else error
        self.url = f"http://{card}"

    def crash(self) -> None:
        self.cards.used.pop(self, None)
        self.ended.set()

    async def stop(self) -> None:
        self.crash()

    async def wait(self) -> None:
        await self.ended.wait()

    @property
    def is_running(self) -> bool:
        return not self.ended.is_set()


class World:
    """An LLM that needs 6000 and a decision model that needs 2400, if there isn't something else"""

    def __init__(self, llm: int | None = 6000, decision: int | None = 2400, keep: float = 0.05, **cards: int) -> None:
        self.cards = FakeCards(**cards)
        self.whisper = FakeWhisper(self.cards)
        self.llm = FakeProgram(self.cards, llm or 0)
        self.decision = FakeProgram(self.cards, decision or 0)
        programs = {LLM: self.llm} if llm else {}
        programs |= {DECISION: self.decision} if decision else {}
        self.scheduler = Scheduler(
            self.cards, self.whisper, programs, whisper_cards=list(cards), margin=200, keep=keep
        )

    @asynccontextmanager
    async def run(self) -> AsyncIterator[Scheduler]:
        await self.scheduler.start()
        try:
            yield self.scheduler
        finally:
            await self.scheduler.close()
        assert not self.llm.is_running and not self.decision.is_running

    async def ask(self, kind: Kind) -> str:
        async with self.scheduler.use(kind) as url:
            return url

    def is_quiet(self) -> bool:
        return all(m.state in (module._State.OFF, module._State.READY) for m in self.scheduler._llamas.values())


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, seconds in {"_LINGER": 0.02, "_PATIENCE": 0.2, "_AVOID": 0.3, "_LOOK_AGAIN": 0.01, "_LOOK_FOR_CARD": 0.01}.items():
        monkeypatch.setattr(module, name, seconds)


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.002)


def run(test: Callable[[], object]) -> None:
    async def with_timeout() -> None:
        async with asyncio.timeout(15):
            await test()

    asyncio.run(with_timeout())


def test_room_for_everything() -> None:
    async def test() -> None:
        world = World(a=10000, b=10000)
        async with world.run() as scheduler:
            # Before anyone asks
            await until(lambda: world.llm.is_running and world.decision.is_running and world.is_quiet())
            for _ in range(5):
                with scheduler.stream():
                    assert (await scheduler.transcribe(SAID, is_draft=False))[0].text == "text"
                    urls = await asyncio.gather(world.ask(LLM), world.ask(DECISION))
                await asyncio.sleep(0.07)
            # Whisper has its own card, as long as there is room
            assert urls == ["http://b", "http://b"]
        assert world.whisper.moves == ["a"]
        assert world.llm.starts == ["b"] and world.decision.starts == ["b"]

    run(test)


def test_whisper_leaves_for_the_llm_and_comes_back() -> None:
    async def test() -> None:
        world = World(decision=None, a=6500)
        async with world.run() as scheduler:
            await asyncio.sleep(0.1)
            # Nobody asked, so Whisper stays
            assert world.whisper.moves == ["a"] and not world.llm.starts
            assert await world.ask(LLM) == "http://a"
            assert world.whisper.card == "ram"

            entered = asyncio.Event()

            async def long_request() -> None:
                async with scheduler.use(LLM):
                    entered.set()
                    await world.llm.wait()
                    raise ConnectionError

            request = asyncio.create_task(long_request())
            await entered.wait()
            world.whisper.can_load.clear()
            with scheduler.stream():
                texts = asyncio.create_task(scheduler.transcribe(SAID, is_draft=False))
                with pytest.raises(Preempted):
                    await request
                await asyncio.sleep(0.05)
                # The audio waits for the model
                assert not texts.done()
                world.whisper.can_load.set()
                assert (await texts)[0].text == "text"
                assert world.whisper.card == "a"
                # The only way while someone is recording
                assert await world.ask(LLM) == "http://None"
            # Goes back to the card by itself
            await until(lambda: world.llm.starts[-1] == "a" and world.is_quiet())
            assert await world.ask(LLM) == "http://a"

    run(test)


def test_whisper_waits_a_while_before_it_leaves() -> None:
    async def test() -> None:
        world = World(decision=None, a=6500, keep=0.3)
        async with world.run() as scheduler:
            asking = asyncio.create_task(world.ask(LLM))
            for _ in range(5):
                # The recording is paused for a moment
                await asyncio.sleep(0.1)
                assert world.whisper.moves == ["a"]
                with scheduler.stream():
                    pass
            assert await asking == "http://a"

    run(test)


def test_whisper_stops_a_model_that_is_loading() -> None:
    async def test() -> None:
        world = World(decision=None, a=6500)
        async with world.run() as scheduler:
            world.llm.can_start.clear()
            asking = asyncio.create_task(world.ask(LLM))
            await until(lambda: world.llm.starts == ["a"])
            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.card == "a"
                assert world.cards.free("a") == 6500 - FakeWhisper.need
            world.llm.can_start.set()
            # Only waits longer
            assert (await asking).startswith("http://")

    run(test)


def test_only_stops_what_it_has_to() -> None:
    async def test() -> None:
        world = World(a=9000)
        async with world.run() as scheduler:
            await world.ask(DECISION)
            await asyncio.sleep(0.07)
            await world.ask(LLM)
            await until(world.is_quiet)
            assert world.llm.is_running and world.decision.is_running and world.whisper.card == "ram"
            async with scheduler.use(LLM):
                with scheduler.stream():
                    await scheduler.transcribe(SAID, is_draft=False)
                    assert world.whisper.card == "a"
                    # Nobody used the other one
                    assert world.llm.is_running and not world.decision.is_running

    run(test)


def test_models_take_turns() -> None:
    async def test() -> None:
        world = World(llm=4000, a=6500)
        async with world.run() as scheduler:
            done: list[Kind] = []

            async def work(kind: Kind) -> None:
                async with scheduler.use(kind):
                    await asyncio.sleep(0.03)
                done.append(kind)

            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)
                await asyncio.gather(*(work(kind) for kind in (LLM, DECISION, LLM, DECISION, LLM)))
                # One swap is enough
                assert len(done) == 5 and sum(a is not b for a, b in zip(done, done[1:])) == 1
                assert world.whisper.moves == ["a"]
                assert None not in world.llm.starts + world.decision.starts

    run(test)


def test_a_model_that_is_always_used_has_to_share() -> None:
    async def test() -> None:
        world = World(llm=4000, a=6500)
        async with world.run() as scheduler:
            await world.ask(LLM)
            is_done = False

            async def work() -> None:
                while not is_done:
                    async with scheduler.use(LLM):
                        await asyncio.sleep(0.02)

            async with asyncio.TaskGroup() as tasks:
                for _ in range(3):
                    tasks.create_task(work())
                await asyncio.sleep(0.05)
                with scheduler.stream():
                    # Without stopping anything in the middle
                    assert await world.ask(DECISION) == "http://a"
                is_done = True

    run(test)


def test_crash() -> None:
    async def test() -> None:
        world = World(decision=None, a=10000)
        async with world.run() as scheduler:
            for _ in range(3):
                with pytest.raises(Preempted):
                    async with scheduler.use(LLM):
                        world.llm.crash()
                        raise ConnectionError
            with pytest.raises(ModelUnavailable):
                await world.ask(LLM)
            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)
            assert world.whisper.moves == ["a"]
            await asyncio.sleep(0.3)
            assert await world.ask(LLM) == "http://a"
            # Problems of the request stay what they are
            with pytest.raises(KeyError):
                async with scheduler.use(LLM):
                    raise KeyError

    run(test)


def test_model_that_never_starts() -> None:
    async def test() -> None:
        world = World(decision=None, a=10000, b=10000)
        world.llm.is_broken = True
        async with world.run() as scheduler:
            with pytest.raises(ModelUnavailable):
                await world.ask(LLM)
            # Every place that there is
            assert sorted(world.llm.starts, key=str) == [None, "a", "b"]
            with pytest.raises(ModelUnavailable):
                await world.ask(DECISION)
            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)

    run(test)


def test_out_of_memory() -> None:
    async def test() -> None:
        world = World(a=10000, b=10000)
        async with world.run() as scheduler:
            with scheduler.stream():
                world.whisper.error = RuntimeError("CUDA out of memory")
                assert await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.moves == ["a", "a"]
                # Another program takes everything
                world.whisper.error = RuntimeError("CUDA out of memory")
                world.cards.used["game"] = "a", 9900
                assert await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.card == "b"

    run(test)


def test_room_to_transcribe() -> None:
    async def test() -> None:
        # Enough for both, but not if Whisper has something to do
        world = World(decision=None, a=FakeWhisper.need + 6000 + 300)
        async with world.run() as scheduler:
            assert await world.ask(LLM) == "http://a"
            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.card == "a" and not scheduler._whisper.failures
                assert scheduler._whisper.need == FakeWhisper.need + module._WHISPER_WORK
                assert await world.ask(LLM) == "http://None"

    run(test)


def test_only_measures_whisper() -> None:
    async def test() -> None:
        world = World(llm=None, decision=900, a=10000)
        world.whisper.can_load.clear()
        starting = asyncio.create_task(world.scheduler.start())
        # Loaded in the meantime
        await until(lambda: world.decision.is_running and world.is_quiet())
        world.whisper.can_load.set()
        await starting
        assert world.scheduler._whisper.need == world.whisper.estimate()
        await world.scheduler.close()

    run(test)


def test_only_measures_the_llm() -> None:
    async def test() -> None:
        world = World(decision=None, a=20000)
        world.llm.can_start.clear()
        # Whisper is loaded in the meantime
        async with world.run() as scheduler:
            world.llm.can_start.set()
            await world.ask(LLM)
            assert scheduler._llamas[LLM].need == await world.llm.estimate("a")

    run(test)


def test_out_of_memory_now_and_then() -> None:
    async def test() -> None:
        world = World(llm=None, decision=None, a=4000)
        async with world.run() as scheduler:
            with scheduler.stream():
                for _ in range(20):
                    world.whisper.error = RuntimeError("CUDA out of memory")
                    assert await scheduler.transcribe(SAID, is_draft=False)
                    assert world.whisper.card == "a"

    run(test)


def test_card_disappears() -> None:
    async def test() -> None:
        world = World(a=10000, b=10000)
        async with world.run() as scheduler:
            await until(lambda: world.llm.is_running and world.decision.is_running and world.is_quiet())
            with scheduler.stream():
                del world.cards.total["a"]
                world.whisper.error = RuntimeError("CUDA error")
                assert await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.card == "b"
                del world.cards.total["b"]
                world.llm.crash()
                world.whisper.error = RuntimeError("CUDA error")
                assert await scheduler.transcribe(SAID, is_draft=False)
                assert world.whisper.card is None
                assert await world.ask(LLM) == "http://None"

    run(test)


def test_no_card() -> None:
    async def test() -> None:
        world = World(decision=None)
        async with world.run() as scheduler:
            with scheduler.stream():
                await scheduler.transcribe(SAID, is_draft=False)
                assert await world.ask(LLM) == "http://None"
            with pytest.raises(ModelUnavailable):
                await world.ask(DECISION)
            assert scheduler.has(LLM) and not scheduler.has(DECISION)
        assert world.whisper.moves == [None]

    run(test)


def test_whisper_that_works_nowhere() -> None:
    async def test() -> None:
        world = World(a=1000)
        world.whisper.works_on_cpu = False
        with pytest.raises(RuntimeError, match="anywhere"):
            await world.scheduler.start()
        await world.scheduler.close()

    run(test)


def test_other_programs_and_the_margin() -> None:
    async def test() -> None:
        world = World(llm=4000, decision=None, a=6450)
        # 100 more than what is left with the margin, and what Whisper needs to transcribe
        world.cards.used["game"] = "a", 200
        async with world.run() as scheduler:
            with scheduler.stream():
                assert await world.ask(LLM) == "http://None"
                del world.cards.used["game"]
                await until(lambda: world.llm.starts[-1] == "a" and world.is_quiet())
                assert await world.ask(LLM) == "http://a"

    run(test)


def test_leaving_while_waiting() -> None:
    async def test() -> None:
        world = World(decision=None, a=10000)
        world.llm.can_start.clear()
        async with world.run():
            asking = asyncio.create_task(world.ask(LLM))
            await until(lambda: bool(world.scheduler._llamas[LLM].waiting))
            asking.cancel()
            await asyncio.wait([asking])
            llama = world.scheduler._llamas[LLM]
            assert not llama.waiting and not llama.uses
            world.llm.can_start.set()
            assert await world.ask(LLM) == "http://a"
            assert not llama.uses

    run(test)


@pytest.mark.parametrize("seed", range(4))
def test_everything_at_once(seed: int) -> None:
    async def test() -> None:
        dice = random.Random(seed)
        world = World(**dice.choice([{"a": 6500}, {"a": 9000}, {"a": 4500, "b": 6500}, {"a": 10000, "b": 12000}]))
        async with world.run() as scheduler:

            async def record() -> None:
                for _ in range(4):
                    await asyncio.sleep(dice.random() / 10)
                    with scheduler.stream():
                        for _ in range(dice.randrange(5)):
                            assert await scheduler.transcribe(SAID, is_draft=False)
                            await asyncio.sleep(dice.random() / 50)

            async def ask(kind: Kind, program: FakeProgram) -> None:
                for _ in range(6):
                    is_done = False
                    while not is_done:
                        try:
                            async with asyncio.timeout(dice.choice([0.03, None, None])), scheduler.use(kind):
                                async with asyncio.timeout(dice.random() / 20):
                                    await program.wait()
                                    raise ConnectionError
                        except TimeoutError:
                            is_done = True
                        except Preempted:
                            pass
                    await asyncio.sleep(dice.random() / 20)

            async with asyncio.TaskGroup() as tasks:
                for _ in range(3):
                    tasks.create_task(record())
                    tasks.create_task(ask(LLM, world.llm))
                    tasks.create_task(ask(DECISION, world.decision))
            assert not scheduler._whisper.uses
            for llama in scheduler._llamas.values():
                assert not llama.uses and not llama.waiting
            assert not scheduler._whisper.failures and not scheduler._whisper.avoid

    run(test)
