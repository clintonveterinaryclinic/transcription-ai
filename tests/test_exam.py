"""Analyses with a real client and server, and a fake llama.cpp and scheduler"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

import grpc
import httpx2
import numpy as np
import pytest

from cvc.transcription.backend.analysis.v1 import analysis_pb2, analysis_pb2_grpc
from cvc.transcription.backend.analysis.v1.analysis_pb2 import Answer, Line, Parent, Question
from transcription_ai import decision
from transcription_ai.decision import Decider, Decision, Head, Progress, combine
from transcription_ai.exam import AnalysisBackend, InvalidExam, to_known, to_questions, with_context
from transcription_ai.scheduler import Kind, Preempted

SIZE = 4


@pytest.fixture
def head(tmp_path: Path) -> Head:
    """Just compares the numbers, without changing them much"""
    weights = {
        "norm.weight": np.ones(SIZE), "norm.bias": np.zeros(SIZE), "q.weight": np.eye(SIZE) * 9, "q.bias": np.zeros(SIZE),
        "k.weight": np.eye(SIZE), "k.bias": np.zeros(SIZE),
    }
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, values in weights.items():
        raw = values.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(values.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    text = json.dumps(header).encode()
    (tmp_path / "head.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + data)
    return Head(tmp_path / "head.safetensors")


class FakeLlama:
    """Tokens are bytes. Picks the first option that is in the text, and answers open questions
    with a word that is in the text after the question."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.asked: list[dict] = []
        self.is_broken = lambda: False
        self.reason = "stop"
        # What the LLM says instead
        self.answer: str | None = None
        self.can_decide = asyncio.Event()
        self.can_decide.set()

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if self.is_broken():
            return httpx2.Response(500, json={"error": {"type": "secret_type"}})
        if request.url.path == "/tokenize":
            assert body["parse_special"]
            return httpx2.Response(200, json={"tokens": [
                {"id": byte, "piece": chr(byte) if byte < 128 else [byte]} for byte in body["content"].encode()
            ]})
        if request.url.path == "/embedding":
            await self.can_decide.wait()
            return httpx2.Response(200, json=[{"embedding": self._read(body)}])
        assert request.url.path == "/v1/chat/completions"
        self.asked.append(body)
        reason = "length" if self.reason == "length" and len(self._numbers(body)) > 2 else "stop"
        content = self.answer or json.dumps({n: None if "weight" in q else f"about {q}" for n, q in self._numbers(body).items()})
        return httpx2.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": content}}]})

    @staticmethod
    def _numbers(body: dict) -> dict[str, str]:
        listed = body["messages"][1]["content"].split("\n\n")[1]
        return dict(line.split(". ", 1) for line in listed.split("\n"))

    def _read(self, body: dict) -> list[list[float]]:
        whole = bytes(body["content"])
        assert len(whole) <= decision.WINDOW
        assert body["embd_normalize"] == -1
        text = whole.decode()
        self.texts.append(text)
        state = text[: text.index("</state>")].lower()
        ends = [end for ((_, end),) in body["pool_groups"]]
        assert ends[-1] == len(whole)
        lines = [whole[:end].decode().rsplit("\n", 1)[1].split(". ", 1)[1] for end in ends[:-1]]
        picked = next((i for i, line in enumerate(lines) if line.lower() in state), len(lines) - 1)
        yes, no = [1.0, 0, 0, 0], [0, 1.0, 0, 0]
        return [*(yes if i == picked else no for i in range(len(lines))), yes]


class FakeScheduler:
    def __init__(self) -> None:
        self.used: list[Kind] = []
        # How many times it takes the model away, after some work was done
        self.preempt = 0

    @asynccontextmanager
    async def use(self, kind: Kind) -> AsyncIterator[str]:
        self.used.append(kind)
        try:
            yield "http://llama"
        except Exception:
            if not self.preempt:
                raise
            self.preempt -= 1
            raise Preempted("taken") from None


@asynccontextmanager
async def connect(llama: FakeLlama, head: Head | None, scheduler: FakeScheduler | None = None, max_open: int = 4):
    transport = httpx2.MockTransport(llama.handle)
    backend = AnalysisBackend(scheduler or FakeScheduler(), head and Decider(head, transport), max_open, transport)
    server = grpc.aio.server()
    analysis_pb2_grpc.add_AnalysisBackendServicer_to_server(backend, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            yield analysis_pb2_grpc.AnalysisBackendStub(channel).Analyze
    finally:
        await server.stop(None)


def run(test: Callable[[], object]) -> None:
    async def with_timeout() -> None:
        async with asyncio.timeout(20):
            await test()

    asyncio.run(with_timeout())


def request(said: str, *questions: Question, known: Iterable[Answer] = ()) -> analysis_pb2.AnalyzeRequest:
    lines = [Line(time_ms=61_500 * i, text=text) for i, text in enumerate(said.split("|"))]
    return analysis_pb2.AnalyzeRequest(lines=lines, questions=questions, known=known)


def show(answer: analysis_pb2.Answer) -> tuple:
    kind = answer.WhichOneof("result")
    return answer.question, getattr(answer, kind) if kind else None


async def collect(call) -> dict:
    found = [show(answer) async for response in call for answer in response.answers]
    assert len(found) == len(dict(found)), "there are two answers to a question"
    return dict(found)


ANIMAL = [
    Question(text="Animal?", options=["Cat", "Dog"]),
    Question(text="Indoors?", options=["Yes", "No"], parent=Parent(question=0, option=0)),
    Question(text="Breed?", parent=Parent(question=0, option=1)),
    Question(text="Vaccines?", options=["Rabies", "Lepto"], parent=Parent(question=0, option=1)),
    Question(text="Which animal then?", parent=Parent(question=0)),
    Question(text="weight?"),
    Question(text="Plan?"),
]


def test_whole_tree(head: Head) -> None:
    async def test() -> None:
        llama, scheduler = FakeLlama(), FakeScheduler()
        async with connect(llama, head, scheduler) as analyze:
            answers = await collect(analyze(request("The dog is here|he gets rabies", *ANIMAL)))
        assert answers == {0: 1, 2: "about Breed? (Already known: Animal? Dog.)", 3: 0, 5: None, 6: "about Plan?"}
        # Everything with options at once, and one request before and one after that
        assert len(llama.texts) == 3
        assert "0:00 The dog is here\n1:01 he gets rabies" in llama.texts[0]
        assert [list(llama._numbers(body).values()) for body in llama.asked] == [
            ["weight?", "Plan?"], ["Breed? (Already known: Animal? Dog.)"],
        ]
        assert scheduler.used.count(Kind.DECISION) == 1 and scheduler.used.count(Kind.LLM) == 2

    run(test)


def asked_decisions(llama: FakeLlama) -> list[str]:
    return sorted(text.split("Select exactly one option.\n")[1].split("\n")[0] for text in llama.texts)


@pytest.mark.parametrize("known, decisions, open_questions, answers", [
    # Someone corrected the animal. The transcription still says it's a dog.
    ([Answer(question=0, option=0)], ["Indoors? (Already known: Animal? Cat.)"], ["weight?", "Plan?"],
     {1: None, 5: None, 6: "about Plan?"}),
    ([Answer(question=0, option=1)], ["Vaccines? (Already known: Animal? Dog.)"],
     ["Breed? (Already known: Animal? Dog.)", "weight?", "Plan?"],
     {2: "about Breed? (Already known: Animal? Dog.)", 3: None, 5: None, 6: "about Plan?"}),
    # Not mentioned
    ([Answer(question=0)], [], ["Which animal then? (Already known: Animal? not mentioned.)", "weight?", "Plan?"],
     {4: "about Which animal then? (Already known: Animal? not mentioned.)", 5: None, 6: "about Plan?"}),
    # Open ones, with words and not mentioned
    ([Answer(question=5, text="4 kilos"), Answer(question=6)],
     ["Animal?", "Indoors? (Already known: Animal? Cat.)", "Vaccines? (Already known: Animal? Dog.)"],
     ["Breed? (Already known: Animal? Dog.)"], {0: 1, 2: "about Breed? (Already known: Animal? Dog.)", 3: None}),
])
def test_known(
    head: Head, known: list[Answer], decisions: list[str], open_questions: list[str], answers: dict[int, object]
) -> None:
    async def test() -> None:
        llama, scheduler = FakeLlama(), FakeScheduler()
        async with connect(llama, head, scheduler) as analyze:
            assert await collect(analyze(request("The dog is here", *ANIMAL, known=known))) == answers
        assert asked_decisions(llama) == decisions
        # What is known already doesn't need a second request
        assert [list(llama._numbers(body).values()) for body in llama.asked] == [open_questions]
        assert scheduler.used.count(Kind.DECISION) == bool(decisions)

    run(test)


# Every question follows the one before it
DEEP = [
    Question(text="A?", options=["Yes", "No"]),
    Question(text="B?", options=["Yes", "No"], parent=Parent(question=0, option=0)),
    Question(text="C?", options=["Yes", "No"], parent=Parent(question=1, option=0)),
    Question(text="D?", parent=Parent(question=2, option=0)),
]


def test_known_deeper(head: Head) -> None:
    """Also closes and opens what is more than one level below it"""

    async def test() -> None:
        llama = FakeLlama()
        async with connect(llama, head) as analyze:
            # Nobody answered A yet, but C and D can't apply anymore
            assert await collect(analyze(request("yes", *DEEP, known=[Answer(question=1, option=1)]))) == {0: 0}
            assert asked_decisions(llama) == ["A?"]
            llama.texts.clear()
            assert await collect(analyze(request("yes", *DEEP, known=[Answer(question=0, option=1)]))) == {}
            assert not llama.texts and not llama.asked
            known = [Answer(question=i, option=0) for i in range(3)]
            context = "D? (Already known: A? Yes. B? Yes. C? Yes.)"
            assert await collect(analyze(request("yes", *DEEP, known=known))) == {3: f"about {context}"}
            assert not llama.texts

    run(test)


def test_known_open_parent(head: Head) -> None:
    """Something only follows an open question if that wasn't mentioned"""

    async def test() -> None:
        questions = [Question(text="Name?"), Question(text="Lost?", options=["Yes", "No"], parent=Parent(question=0))]
        async with connect(FakeLlama(), head) as analyze:
            assert await collect(analyze(request("yes", *questions, known=[Answer(question=0, text="Bella")]))) == {}
            assert await collect(analyze(request("yes", *questions, known=[Answer(question=0)]))) == {1: 0}

    run(test)


def test_everything_known() -> None:
    """Doesn't use any model, so it works without them"""

    async def test() -> None:
        llama, scheduler = FakeLlama(), FakeScheduler()
        llama.is_broken = lambda: True
        known = [Answer(question=0, option=0, confidence=0.5), Answer(question=1), Answer(question=5), Answer(question=6, text="Rest")]
        async with connect(llama, None, scheduler) as analyze:
            assert await collect(analyze(request("dog", *ANIMAL, known=known))) == {}
        assert not scheduler.used

    run(test)


def test_known_without_decision_model() -> None:
    async def test() -> None:
        async with connect(FakeLlama(), None) as analyze:
            # Only open ones are left
            answers = await collect(analyze(request("dog", *ANIMAL, known=[Answer(question=0)])))
            assert answers.keys() == {4, 5, 6}
            # The next one has options
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await collect(analyze(request("dog", *ANIMAL, known=[Answer(question=0, option=0)])))
            assert error.value.code() == grpc.StatusCode.UNAVAILABLE

    run(test)


def test_known_and_preempted(head: Head) -> None:
    async def test() -> None:
        llama, scheduler = FakeLlama(), FakeScheduler()
        scheduler.preempt = 2
        llama.is_broken = lambda: scheduler.preempt > 0
        async with connect(llama, head, scheduler) as analyze:
            answers = await collect(analyze(request("rabies", *ANIMAL, known=[Answer(question=0, option=1)])))
        assert answers == {2: "about Breed? (Already known: Animal? Dog.)", 3: 0, 5: None, 6: "about Plan?"}
        assert asked_decisions(llama) == ["Vaccines? (Already known: Animal? Dog.)"]
        assert len(llama.asked) == 1 and len(scheduler.used) == 4

    run(test)


@pytest.mark.parametrize("known", [
    [Answer(question=-1)],
    [Answer(question=len(ANIMAL))],
    [Answer(question=0, option=2)],
    [Answer(question=0, option=-1)],
    # The wrong kind
    [Answer(question=0, text="Dog")],
    [Answer(question=5, option=0)],
    [Answer(question=5, text=" ")],
    # Twice, also if they are the same
    [Answer(question=0, option=1), Answer(question=0, option=1)],
])
def test_invalid_known(known: list[Answer]) -> None:
    with pytest.raises(InvalidExam):
        to_known(known, to_questions(ANIMAL))

    async def test() -> None:
        async with connect(FakeLlama(), None) as analyze:
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await collect(analyze(request("dog", *ANIMAL, known=known)))
            assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    run(test)


def test_not_mentioned(head: Head) -> None:
    async def test() -> None:
        async with connect(FakeLlama(), head) as analyze:
            answers = await collect(analyze(request("Hello", *ANIMAL[:5])))
        assert answers == {0: None, 4: "about Which animal then? (Already known: Animal? not mentioned.)"}

    run(test)


def test_open_first(head: Head) -> None:
    """Open questions don't wait for the decisions, and are sent right away"""

    async def test() -> None:
        llama = FakeLlama()
        llama.can_decide.clear()
        async with connect(llama, head) as analyze:
            call = analyze(request("dog", *ANIMAL))
            responses = aiter(call)
            first = await anext(responses)
            assert [show(answer) for answer in first.answers] == [(5, None), (6, "about Plan?")]
            llama.can_decide.set()
            assert (await collect(responses)).keys() == {0, 2, 3}

    run(test)


def test_long(head: Head) -> None:
    """It's read in parts, and what is in any of them counts"""

    async def test() -> None:
        llama = FakeLlama()
        said = [f"line {i} " + "é" * 40 for i in range(120)]
        said[70] = "it is a dog"
        async with connect(llama, head) as analyze:
            assert await collect(analyze(request("|".join(said), *ANIMAL[:1]))) == {0: 1}
        assert len(llama.texts) > 2
        for i in range(120):
            assert any(f"line {i} " in text for text in llama.texts) or i == 70

    run(test)


def test_preempted(head: Head) -> None:
    """It goes on by itself, and doesn't read anything twice"""

    async def test() -> None:
        llama = FakeLlama()
        questions = [Question(text=f"{i}?", options=["Dog", "Cat"]) for i in range(8)]
        decider = Decider(head, httpx2.MockTransport(llama.handle))
        progress, seen = Progress(), []
        asked = [decision.Question(question.text, tuple(question.options)) for question in questions]
        async for index, _ in decider.decide("http://llama", ["dog"], asked, progress):
            seen.append(index)
            if len(seen) == 3:
                break
        before = len(progress.read)
        assert before >= 3
        llama.texts.clear()
        assert {i async for i, _ in decider.decide("http://llama", ["dog"], asked, progress)} == set(range(8))
        assert len(llama.texts) == 8 - before

    run(test)


@pytest.mark.parametrize("questions, count", [(ANIMAL[:1], 1), (ANIMAL[5:], 2)])
def test_preempted_twice(head: Head, questions: list[Question], count: int) -> None:
    """The client doesn't notice when a model is taken away"""

    async def test() -> None:
        llama, scheduler = FakeLlama(), FakeScheduler()
        scheduler.preempt = 2
        llama.is_broken = lambda: scheduler.preempt > 0
        async with connect(llama, head, scheduler) as analyze:
            assert len(await collect(analyze(request("dog", *questions)))) == count
        assert len(scheduler.used) == 3

    run(test)


def test_too_many_questions(head: Head) -> None:
    async def test() -> None:
        llama = FakeLlama()
        llama.reason = "length"
        questions = [Question(text=f"{i}?") for i in range(25)]
        async with connect(llama, None) as analyze:
            assert await collect(analyze(request("dog", *questions))) == {i: f"about {i}?" for i in range(25)}

    run(test)


def test_problems(head: Head) -> None:
    async def status(call) -> grpc.StatusCode:
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await collect(call)
        assert "secret" not in error.value.details()
        return error.value.code()

    async def test() -> None:
        llama = FakeLlama()
        async with connect(llama, head) as analyze:
            assert await status(analyze(request("dog"))) == grpc.StatusCode.INVALID_ARGUMENT
            llama.answer = "secret"
            assert await status(analyze(request("dog", *ANIMAL[5:]))) == grpc.StatusCode.UNAVAILABLE
            llama.is_broken = lambda: True
            assert await status(analyze(request("dog", *ANIMAL[:2]))) == grpc.StatusCode.UNAVAILABLE
        async with connect(FakeLlama(), None) as analyze:
            assert await status(analyze(request("dog", *ANIMAL))) == grpc.StatusCode.UNAVAILABLE
        async with connect(FakeLlama(), head, max_open=0) as analyze:
            assert await status(analyze(request("dog", *ANIMAL))) == grpc.StatusCode.RESOURCE_EXHAUSTED
        async with connect(FakeLlama(), head) as analyze:
            long = Question(text="a" * 4000, options=["Yes", "No"])
            assert await status(analyze(request("dog", long))) == grpc.StatusCode.OUT_OF_RANGE

    run(test)


@pytest.mark.parametrize("questions", [
    [Question(text=" ")],
    [Question(text="a", options=["b", ""])],
    [Question(text="a", parent=Parent(question=0))],
    [Question(text="a"), Question(text="b", parent=Parent(question=0, option=0))],
])
def test_invalid_questions(questions: list[Question]) -> None:
    with pytest.raises(InvalidExam):
        to_questions(questions)


def test_context() -> None:
    questions = to_questions([*ANIMAL[:1], Question(text="Coat?", options=["Long", "Short"], parent=Parent(question=0, option=1)),
                              Question(text="Matted?", parent=Parent(question=1, option=0))])
    assert with_context(questions, 0) == "Animal?"
    assert with_context(questions, 2) == "Matted? (Already known: Animal? Dog. Coat? Long.)"


@pytest.mark.parametrize("parts, option, confidence", [
    ([[0.9, 0.05, 0.05]], 0, 0.9),
    ([[0.05, 0.05, 0.9]], None, 0.9),
    # Only said in one part
    ([[0.05, 0.05, 0.9], [0.02, 0.96, 0.02], [0.05, 0.05, 0.9]], 1, 0.89),
    # They disagree
    ([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]], 0, 0.475),
])
def test_combine(parts: list[list[float]], option: int | None, confidence: float) -> None:
    decided = combine([np.array(part) for part in parts])
    assert decided.option == option
    assert decided.confidence == pytest.approx(confidence, abs=0.02)
    assert isinstance(decided, Decision)
