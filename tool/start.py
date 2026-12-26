"""Where the built service starts. PyInstaller needs a file outside of the package, or the
imports with a dot don't work."""

from transcription_ai.__main__ import main

main()
