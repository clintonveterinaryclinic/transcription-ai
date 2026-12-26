#!/usr/bin/env bash
# Builds the service as one folder that doesn't need Python: dist/transcription-ai
#
# It isn't a single file, because that would unpack 2 GB of CUDA libraries every time it
# starts. llama-server is in the folder too, but not the models.
#
# Only for x86 and NVIDIA graphics cards. Only needs Docker. Downloads about 2 GB the first
# time.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ ! -d local-dev/proto ]; then
  echo "There are no protos. Run: git submodule update --init" >&2
  exit 1
fi

# Files of an older version would stay otherwise
rm -rf dist/transcription-ai
docker build --platform linux/amd64 --target folder --output dist .
echo "Built dist/transcription-ai"
