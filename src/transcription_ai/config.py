"""Loads the environment variables"""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self


class ConfigError(Exception):
    """An environment variable is missing or isn't allowed"""


def _find_llama() -> str:
    """The llama-server that make build adds, or the name to look for in PATH"""
    built = Path(sys.executable).parent / "llama.cpp" / "llama-server"
    return str(built) if getattr(sys, "frozen", False) and built.is_file() else "llama-server"


def _number(env: Mapping[str, str], name: str, default: int | None, low: int, high: int) -> int:
    text = env.get(name) or ("" if default is None else str(default))
    if not (text.isascii() and text.isdigit() and low <= int(text) <= high):
        raise ConfigError(f"{name} has to be a number from {low} to {high}, not {text!r}")
    return int(text)


def _is_on(env: Mapping[str, str], name: str, default: bool) -> bool:
    text = env.get(name) or str(default).lower()
    if text not in ("true", "false"):
        raise ConfigError(f"{name} has to be true or false, not {text!r}")
    return text == "true"


@dataclass(frozen=True)
class Config:
    # Port to listen on
    port: int

    # IP to listen on. All of them if it's None.
    ip: str | None = None

    # How many streams can be open at once
    max_streams: int = 8

    # Directory with the model
    whisper_model: str = "models/large-v3"

    # cuda for an NVIDIA graphics card, or cpu
    whisper_device: str = "cuda"

    # How exact the model calculates. Less exact needs less memory.
    whisper_compute_type: str = "int8_float16"

    # Language that is spoken, like en. None detects it for every sentence.
    language: str | None = "en"

    # How long Whisper stays on the graphics card after the last stream, if something else
    # needs the memory
    whisper_keep_seconds: int = 15

    # Graphics cards to leave alone, with their number or UUID from nvidia-smi -L
    gpu_exclude: tuple[str, ...] = ()

    # How much memory of every graphics card to leave free, in MiB
    gpu_margin_mb: int = 200

    # The program that runs the models below. Either a path, or a name to look for in PATH.
    llama_server: str = _find_llama()

    # File with the LLM. None if there isn't one, then chats don't work.
    llm_model: str | None = None

    # How long all the chats that are answered at the same time can be together, in tokens
    llm_context: int = 32768

    # File with the model for decisions. None if there isn't one.
    decision_model: str | None = None

    # Keep the files of the LLM and the decision model in the RAM, also when nobody uses them
    lock_models: bool = False

    # How many chats can be open at once, also the ones that wait for their turn
    max_chats: int = 20

    @property
    def address(self) -> str:
        """What to listen on, the way grpc wants it"""
        # [::] is every IPv6 and IPv4 address
        return f"{self.ip or '[::]'}:{self.port}"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Self:
        device = env.get("AI_WHISPER_DEVICE") or cls.whisper_device
        if device not in ("cuda", "cpu"):
            raise ConfigError(f"AI_WHISPER_DEVICE has to be cuda or cpu, not {device!r}")
        language = env.get("AI_LANGUAGE") or cls.language
        return cls(
            port=_number(env, "AI_GRPC_PORT", None, 1, 65535),
            ip=env.get("AI_GRPC_IP") or None,
            max_streams=_number(env, "AI_MAX_STREAMS", cls.max_streams, 1, 100),
            whisper_model=env.get("AI_WHISPER_MODEL") or cls.whisper_model,
            whisper_device=device,
            whisper_compute_type=env.get("AI_WHISPER_COMPUTE_TYPE")
            # The processor can't use float16
            or ("int8" if device == "cpu" else cls.whisper_compute_type),
            language=None if language == "auto" else language,
            whisper_keep_seconds=_number(env, "AI_WHISPER_KEEP_SECONDS", cls.whisper_keep_seconds, 0, 86400),
            gpu_exclude=tuple(card.strip() for card in env.get("AI_GPU_EXCLUDE", "").split(",") if card.strip()),
            gpu_margin_mb=_number(env, "AI_GPU_MARGIN_MB", cls.gpu_margin_mb, 0, 100_000),
            llama_server=env.get("AI_LLAMA_SERVER") or cls.llama_server,
            llm_model=env.get("AI_LLM_MODEL") or None,
            llm_context=_number(env, "AI_LLM_CONTEXT", cls.llm_context, 4096, 1_000_000),
            decision_model=env.get("AI_DECISION_MODEL") or None,
            lock_models=_is_on(env, "AI_LOCK_MODELS", cls.lock_models),
            max_chats=_number(env, "AI_MAX_CHATS", cls.max_chats, 1, 1000),
        )
