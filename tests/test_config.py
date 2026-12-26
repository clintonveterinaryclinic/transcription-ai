import pytest

from transcription_ai.config import Config, ConfigError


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
            "AI_WHISPER_DEVICE_INDEX": "1",
            "AI_LANGUAGE": "auto",
        }
    )
    assert config.address == "127.0.0.1:8083"
    assert (config.max_streams, config.whisper_model, config.whisper_device_index) == (2, "tiny", 1)
    # The processor can't use float16
    assert config.whisper_compute_type == "int8"
    assert config.language is None


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"AI_GRPC_PORT": "0"},
        {"AI_GRPC_PORT": "x"},
        {"AI_GRPC_PORT": "1", "AI_MAX_STREAMS": "0"},
        {"AI_GRPC_PORT": "1", "AI_WHISPER_DEVICE": "gpu"},
    ],
)
def test_invalid(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="has to be"):
        Config.from_env(env)
