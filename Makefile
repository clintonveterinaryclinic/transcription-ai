# Run "make help" to see what it can do

# The virtual environment, if there is one
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# The model that "make model" downloads. Empty for the default one.
MODEL ?=

# For run. The dev container forwards the port, so there it has to listen on all addresses.
RUN_ENV := AI_GRPC_IP=127.0.0.1 AI_GRPC_PORT=8083
ifneq ($(wildcard /.dockerenv),)
RUN_ENV := AI_GRPC_PORT=50051
endif

.PHONY: build proto model run test help

# It isn't a single file, because that would unpack 2 GB of CUDA libraries every time it
# starts. Files of an older version would stay without the first line.
build: | local-dev/proto ## Build the folder dist/transcription-ai, for x86 and NVIDIA. Only needs Docker, downloads 2 GB.
	rm -rf dist/transcription-ai
	docker build --platform linux/amd64 --target folder --output dist .
	@echo "Built dist/transcription-ai"

proto: | local-dev/proto ## Generate the Python code for the protos
	$(PYTHON) tool/apply_proto.py

model: ## Download Whisper large-v3, or another model with MODEL=base.en
	$(PYTHON) tool/download_model.py $(MODEL)

run: ## Start the service on port 8083 of this computer
	$(RUN_ENV) PYTHONPATH=src $(PYTHON) -m transcription_ai

test: ## Run the tests
	$(PYTHON) -m pytest

help: ## Show this list
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "  make %-12s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

local-dev/proto:
	@echo "There are no protos. Run: git submodule update --init" >&2; exit 1
