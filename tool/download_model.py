"""Downloads a Whisper model into models/, about 3 GB for the default one.

Usage: python tool/download_model.py [name]
"""

import sys
from pathlib import Path

from faster_whisper import download_model


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "large-v3"
    directory = Path(__file__).parent.parent / "models" / name
    download_model(name, output_dir=str(directory))
    print(f"Downloaded {name} to {directory}")


if __name__ == "__main__":
    main()
