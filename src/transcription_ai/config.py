"""Loads the environment variables"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self


class ConfigError(Exception):
    """An environment variable is missing or isn't allowed"""


def _number(env: Mapping[str, str], name: str, default: int | None, low: int, high: int) -> int:
    text = env.get(name) or ("" if default is None else str(default))
    if not (text.isascii() and text.isdigit() and low <= int(text) <= high):
        raise ConfigError(f"{name} has to be a number from {low} to {high}, not {text!r}")
    return int(text)


@dataclass(frozen=True)
class Config:
    # Port to listen on
    port: int

    # IP to listen on. All of them if it's None.
    ip: str | None = None

    # How many streams can be open at once
    max_streams: int = 8

    # Directory with the model, or the name of one that is downloaded
    whisper_model: str = "models/large-v3"

    # cuda for an NVIDIA graphics card, or cpu
    whisper_device: str = "cuda"

    # Which graphics card, if there is more than one
    whisper_device_index: int = 0

    # How exact the model calculates. Less exact needs less memory.
    whisper_compute_type: str = "int8_float16"

    # Language that is spoken, like en. None detects it for every sentence.
    language: str | None = "en"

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
            whisper_device_index=_number(env, "AI_WHISPER_DEVICE_INDEX", cls.whisper_device_index, 0, 63),
            whisper_compute_type=env.get("AI_WHISPER_COMPUTE_TYPE")
            # The processor can't use float16
            or ("int8" if device == "cpu" else cls.whisper_compute_type),
            language=None if language == "auto" else language,
        )
