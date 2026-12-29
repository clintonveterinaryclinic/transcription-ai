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

NAME := transcription-ai
# The service looks for its settings here
ENV_FILE := $(DESTDIR)/etc/transcription/$(NAME).env

PROGRAM := $(DESTDIR)/opt/$(NAME)
MODELS := $(DESTDIR)/srv/models

.PHONY: build install install-models uninstall proto model run test help

# It isn't a single file, because that would unpack 2 GB of CUDA libraries every time it
# starts. Files of an older version would stay without the first line.
build: | local-dev/proto ## Build the folder dist/transcription-ai, for x86 and NVIDIA. Only needs Docker, downloads 2 GB.
	rm -rf dist/transcription-ai
	docker build --platform linux/amd64 --target folder --output dist .
	@echo "Built dist/transcription-ai"

# Copied next to the old version first, because that takes a while and it could be running
install: | dist/transcription-ai ## Install or update the service, after make build. Needs sudo.
	install -d -m 755 $(dir $(PROGRAM)) $(dir $(ENV_FILE))
	rm -rf $(PROGRAM).new
	cp -r dist/$(NAME) $(PROGRAM).new
	rm -rf $(PROGRAM)
	mv $(PROGRAM).new $(PROGRAM)
	install -D -m 644 deploy/$(NAME).service $(DESTDIR)/etc/systemd/system/$(NAME).service
	[ -e $(ENV_FILE) ] || install -m 644 deploy/$(NAME).env $(ENV_FILE)
# With DESTDIR, the files only go in that directory and the service isn't touched
ifndef DESTDIR
	systemctl daemon-reload
	systemctl enable $(NAME)
	systemctl try-restart $(NAME)
	@systemctl is-active --quiet $(NAME) || echo "Check $(ENV_FILE), then run: sudo systemctl start $(NAME)"
endif

install-models: | models ## Copy the new files in models to /srv/models, for the service. Needs sudo.
	install -d -m 755 $(MODELS)
	cp -ru --no-preserve=mode,ownership models/. $(MODELS)/

uninstall: ## Remove the service, but keep the settings and models. Needs sudo.
ifndef DESTDIR
	-systemctl disable --now $(NAME)
endif
	rm -rf $(PROGRAM) $(PROGRAM).new $(DESTDIR)/etc/systemd/system/$(NAME).service
ifndef DESTDIR
	systemctl daemon-reload
endif
	@echo "Kept $(ENV_FILE) and $(MODELS)"

proto: | local-dev/proto ## Generate the Python code for the protos
	$(PYTHON) tool/apply_proto.py

model: ## Download Whisper large-v3, or another model with MODEL=base.en
	$(PYTHON) tool/download_model.py $(MODEL)

run: ## Start the service on port 8083 of this computer
	$(RUN_ENV) PYTHONPATH=src $(PYTHON) -m transcription_ai

test: ## Run the tests
	$(PYTHON) -m pytest

help: ## Show this list
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "  make %-15s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

local-dev/proto:
	@echo "There are no protos. Run: git submodule update --init" >&2; exit 1

dist/transcription-ai:
	@echo "It isn't built yet. Run: make build" >&2; exit 1

models:
	@echo "There are no models. Run: make model" >&2; exit 1
