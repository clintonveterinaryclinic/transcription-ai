"""Downloads a model into models/. Without a name it's the default Whisper model, about 3 GB.

Usage: python tool/download_model.py [name]
"""

import sys
from pathlib import Path

from faster_whisper import download_model
from huggingface_hub import hf_hub_download

# Models for llama.cpp: the repo, its version, and the files. Every other name is a Whisper
# model.
GGUFS = {
    # LLM, 2.7 GB, for a laptop
    "qwen3.5-4b": ("unsloth/Qwen3.5-4B-GGUF", None, ["Qwen3.5-4B-Q4_K_M.gguf"]),
    # LLM, 5.7 GB, needs a graphics card with 10 GB
    "qwen3.5-9b": ("unsloth/Qwen3.5-9B-GGUF", None, ["Qwen3.5-9B-Q4_K_M.gguf"]),
    # Decision model, 2 GB. Made from StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 by
    # someone else, so always the version that was tested.
    "strands-decider-2b-v1": (
        "ArminBurkhardt/strands-decider-2B-qwen3.5-v1-2610-GGUF",
        "6a4d2f0fbf7d241e7d4a240e16544409dcc036cb",
        ["strands-decider-2B-qwen3.5-v1-2610-Q8_0.gguf", "head.safetensors", "LICENSE.md"],
    ),
}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "large-v3"
    directory = Path(__file__).parent.parent / "models" / name
    if name in GGUFS:
        repo, version, files = GGUFS[name]
        for file in files:
            hf_hub_download(repo, file, revision=version, local_dir=directory)
    else:
        download_model(name, output_dir=str(directory))
    print(f"Downloaded {name} to {directory}")


if __name__ == "__main__":
    main()
