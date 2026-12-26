"""Builds the service as one folder that doesn't need Python: dist/transcription-ai

Use make build, it also adds llama-server. The folder only works on the same or a newer
version of the operating system than the one it was built on.
"""

import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import apply_proto

NAME = "transcription-ai"

# They are loaded by name at the start, so PyInstaller can't see that they are needed
CUDA_PACKAGES = ["nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12"]


def cuda_arguments() -> list[str]:
    """Copies the CUDA libraries, and the lists of files that the service finds them with"""
    arguments = []
    for package in CUDA_PACKAGES:
        try:
            found = distribution(package)
        except PackageNotFoundError:
            print(f"{package} isn't installed, so the graphics card needs the one from the operating system")
            continue
        arguments += ["--copy-metadata", package]
        for file in found.files or ():
            if ".so" in file.name:
                # As data, so PyInstaller doesn't move them or look for what they need
                arguments += ["--add-data", f"{file.locate()}:{file.parent}"]
    return arguments


def remove_copies(directory: Path) -> None:
    """PyInstaller also adds some of the CUDA libraries by itself, which is almost 1 GB"""
    ours = {file.name for file in (directory / "nvidia").rglob("*.so*")}
    for file in directory.glob("*.so*"):
        if file.name in ours:
            file.unlink()


def main() -> int:
    if error := apply_proto.main():
        return error
    root = apply_proto.ROOT
    command = [
        *(sys.executable, "-m", "PyInstaller"),
        *("--onedir", "--clean", "--noconfirm", "--log-level=WARN"),
        *("--name", NAME),
        # Has the speech detector
        *("--collect-data", "faster_whisper"),
        *cuda_arguments(),
        *("--paths", str(apply_proto.SOURCE_DIR)),
        *("--distpath", str(root / "dist")),
        *("--workpath", str(root / "build")),
        *("--specpath", str(root / "build")),
        str(root / "tool" / "start.py"),
    ]
    if error := subprocess.run(command).returncode:
        return error
    remove_copies(root / "dist" / NAME / "_internal")
    print(f"Built {root / 'dist' / NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
