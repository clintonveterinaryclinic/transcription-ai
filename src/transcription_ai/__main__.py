import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

import grpc

from cvc.transcription.backend.analysis.v1 import analysis_pb2_grpc
from cvc.transcription.backend.chat.v1 import chat_pb2_grpc
from cvc.transcription.backend.transcription.v1 import transcription_pb2_grpc

from . import log, weights
from .cards import Cards
from .chat import ChatBackend
from .config import Config, ConfigError
from .decision import Decider, Head
from .exam import AnalysisBackend
from .llama import LlamaServer
from .llm import Llm
from .scheduler import Kind, Scheduler
from .service import TranscriptionBackend
from .speech import Detector, Splitter
from .whisper import Whisper

logger = logging.getLogger(__name__)


# How many requests each model does at the same time
_LLM_PARALLEL = 2
_DECISION_PARALLEL = 2


def _llm_server(config: Config, model: str) -> LlamaServer:
    # One chat can use all of the context, if the others don't need it
    size = ["--ctx-size", str(config.llm_context), "--parallel", str(_LLM_PARALLEL), "--kv-unified"]
    # In MiB of the RAM, so the next message in a chat is answered faster
    return LlamaServer(config.llama_server, model, size, ["--cache-ram", "1024"])


def _decision_server(config: Config, model: str) -> LlamaServer:
    # It has to read everything at once. The model can't read more than 4096.
    size = ["--ctx-size", "8192", "--parallel", str(_DECISION_PARALLEL), "--kv-unified"]
    size += ["--batch-size", "4096", "--ubatch-size", "4096"]
    return LlamaServer(config.llama_server, model, size, ["--embeddings", "--pooling", "last"])


def _make_scheduler(config: Config) -> tuple[Scheduler, Decider | None]:
    """Finds the cards and models. Raises OSError if there is no Whisper. The other models are
    only left out."""
    whisper = Whisper(config)
    programs: dict[Kind, LlamaServer] = {}
    decider = None
    try:
        if config.llm_model:
            programs[Kind.LLM] = _llm_server(config, config.llm_model)
        else:
            logger.warning("AI_LLM_MODEL isn't set, so chats don't work")
    except OSError as error:
        logger.error("Chats don't work: %s", error)
    try:
        if config.decision_model:
            server = _decision_server(config, config.decision_model)
            decider = Decider(Head(Path(config.decision_model).with_name("head.safetensors")))
            programs[Kind.DECISION] = server
        else:
            logger.warning("AI_DECISION_MODEL isn't set, so question trees don't work")
    except (OSError, ValueError, KeyError) as error:
        logger.error("Question trees don't work: %s", error)

    cards = Cards(config.gpu_exclude)
    uuids = [card.uuid for card in cards.read()]
    # Whisper has to use the same numbers for them. CUDA reads this the first time it's used.
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    scheduler = Scheduler(
        cards,
        whisper,
        programs,
        whisper_cards=uuids if config.whisper_device == "cuda" else [],
        margin=config.gpu_margin_mb,
        keep=config.whisper_keep_seconds,
    )
    return scheduler, decider


async def serve(config: Config) -> None:
    """Runs the server until the process is told to stop"""
    scheduler, decider = _make_scheduler(config)
    try:
        await scheduler.start()
        if config.lock_models:
            # After Whisper, so it doesn't have to share the disk
            models = {Kind.LLM: config.llm_model, Kind.DECISION: config.decision_model}
            weights.lock_later([path for kind, path in models.items() if path and scheduler.has(kind)])
        await _serve(config, scheduler, decider)
    finally:
        await scheduler.close()


async def _serve(config: Config, scheduler: Scheduler, decider: Decider | None) -> None:
    server = grpc.aio.server(
        options=[
            # By default, a second server could use the same port without an error, and
            # each of them would get some of the connections
            ("grpc.so_reuseport", 0),
            # Notice within half a minute when a client is gone without saying so
            ("grpc.keepalive_time_ms", 20_000),
            ("grpc.keepalive_timeout_ms", 10_000),
        ]
    )
    backend = TranscriptionBackend(scheduler, lambda: Splitter(Detector()), config.max_streams)
    transcription_pb2_grpc.add_TranscriptionBackendServicer_to_server(backend, server)
    llm = Llm(scheduler) if scheduler.has(Kind.LLM) else None
    chat_pb2_grpc.add_ChatBackendServicer_to_server(ChatBackend(llm, config.max_chats), server)
    analysis = AnalysisBackend(scheduler, decider, config.max_chats)
    analysis_pb2_grpc.add_AnalysisBackendServicer_to_server(analysis, server)
    server.add_insecure_port(config.address)

    # Python ignores SIGTERM when it's the first process of a container
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, stop.set)

    await server.start()
    logger.info("Listening on %s", config.address)
    await stop.wait()
    logger.info("Stopping")
    # Streams only end when a recording does, so don't wait for them
    await server.stop(grace=None)


def main() -> None:
    log.setup()
    try:
        config = Config.from_env()
    except ConfigError as error:
        logger.error("Unable to load the config from the environment: %s", error)
        sys.exit(1)
    logger.info("Config: %s", config)

    try:
        asyncio.run(serve(config))
    except (RuntimeError, OSError) as error:
        # There is no model, it doesn't fit anywhere, or grpc can't use the port
        logger.error("Unable to run: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
