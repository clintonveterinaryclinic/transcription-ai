import sys
from pathlib import Path

import pytest

from transcription_ai.config import Config, ConfigError, _find_llama


def test_defaults() -> None:
    config = Config.from_env({"AI_GRPC_PORT": "50051"})
    assert config == Config(port=50051)
    assert config.address == "[::]:50051"
    assert config.language == "en"


def test_everything() -> None:
    config = Config.from_env(
        {
            "AI_GRPC_PORT": "8083",
            "AI_GRPC_IP": "127.0.0.1",
            "AI_MAX_STREAMS": "2",
            "AI_WHISPER_MODEL": "tiny",
            "AI_WHISPER_DEVICE": "cpu",
            "AI_WHISPER_KEEP_SECONDS": "0",
            "AI_GPU_EXCLUDE": "0, GPU-1,",
            "AI_GPU_MARGIN_MB": "500",
            "AI_LANGUAGE": "auto",
            "AI_LLAMA_SERVER": "/llama/llama-server",
            "AI_LLM_MODEL": "llm.gguf",
            "AI_LLM_CONTEXT": "16384",
            "AI_DECISION_MODEL": "decision.gguf",
            "AI_LOCK_MODELS": "true",
            "AI_MAX_CHATS": "3",
        }
    )
    assert config.address == "127.0.0.1:8083"
    assert (config.max_streams, config.whisper_model, config.whisper_keep_seconds) == (2, "tiny", 0)
    # The processor can't use float16
    assert config.whisper_compute_type == "int8"
    assert config.language is None
    assert config.lock_models
    assert (config.gpu_exclude, config.gpu_margin_mb) == (("0", "GPU-1"), 500)
    assert (config.llama_server, config.llm_model) == ("/llama/llama-server", "llm.gguf")
    assert (config.llm_context, config.decision_model, config.max_chats) == (16384, "decision.gguf", 3)


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"AI_GRPC_PORT": "0"},
        {"AI_GRPC_PORT": "x"},
        {"AI_GRPC_PORT": "1", "AI_MAX_STREAMS": "0"},
        {"AI_GRPC_PORT": "1", "AI_WHISPER_DEVICE": "gpu"},
        {"AI_GRPC_PORT": "1", "AI_LLM_CONTEXT": "0"},
        {"AI_GRPC_PORT": "1", "AI_LOCK_MODELS": "yes"},
    ],
)
def test_invalid(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="has to be"):
        Config.from_env(env)


def test_built_llama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    program = tmp_path / "llama.cpp" / "llama-server"
    program.parent.mkdir()
    program.touch()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "transcription-ai"))
    # Not in development, even if there is one
    assert _find_llama() == "llama-server"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert _find_llama() == str(program)
    program.unlink()
    assert _find_llama() == "llama-server"
