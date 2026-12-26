#!/bin/sh

# Refresh local-dev
echo Refreshing local-dev...
git submodule update --init --remote --merge
echo Done!

# Add the apply alias once
grep -q "alias apply=" /home/vscode/.bashrc || \
  echo "alias apply='python /workspaces/transcription-ai/tool/apply_proto.py'" >> /home/vscode/.bashrc

# Install the dependencies. The ones for the graphics card are more than 1 GB, so only
# if the container has one.
extras=dev
command -v nvidia-smi > /dev/null && extras=dev,cuda
pip install --user -e "$(dirname "$0")/..[$extras]"
