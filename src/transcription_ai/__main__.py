import asyncio
import logging
import signal
import sys

import grpc

from cvc.transcription.backend.transcription.v1 import transcription_pb2_grpc

from . import log
from .config import Config, ConfigError
from .service import TranscriptionBackend
from .speech import Detector, Splitter
from .whisper import Whisper

logger = logging.getLogger(__name__)


async def serve(config: Config, whisper: Whisper) -> None:
    """Runs the server until the process is told to stop"""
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
    backend = TranscriptionBackend(whisper, lambda: Splitter(Detector()), config.max_streams)
    transcription_pb2_grpc.add_TranscriptionBackendServicer_to_server(backend, server)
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

    logger.info("Loading Whisper")
    try:
        whisper = Whisper(config)
    except (RuntimeError, ValueError, OSError) as error:
        # No model, no graphics card, or not enough memory on it
        logger.error("Unable to load Whisper: %s", error)
        sys.exit(1)

    try:
        asyncio.run(serve(config, whisper))
    except RuntimeError as error:
        # What grpc raises when it can't use the port
        logger.error("Problem running the gRPC server: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
