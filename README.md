# Transcription AI
Turns speech into text for the [transcription server](https://github.com/clintonveterinaryclinic/transcription-server), while someone is still talking. Written in Python, with [Whisper](https://github.com/openai/whisper) large-v3 on an NVIDIA graphics card.

It's stateless: it gets audio, sends back text, and saves neither. It never logs what is said.

## Getting started
```
git clone --recurse-submodules https://github.com/clintonveterinaryclinic/transcription-ai.git
```
Open it in its dev container, [download the model](#models), then press F5.

Shared protos, env files, Bruno requests and the compose stack are in the `local-dev` submodule. See its README for ports and how to change them.

### Without a graphics card
The dev container only gets the graphics card if the host has the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Without it, or without an NVIDIA card, use a small model on the processor. That makes more mistakes, but is enough for development:
```
python tool/download_model.py base.en
AI_GRPC_PORT=50051 AI_WHISPER_DEVICE=cpu AI_WHISPER_MODEL=models/base.en python -m transcription_ai
```

### Without the dev container
It needs Python 3.13 or newer:
```
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev,cuda]'
python tool/apply_proto.py
python tool/download_model.py
AI_GRPC_IP=127.0.0.1 AI_GRPC_PORT=8083 python -m transcription_ai
```
`cuda` has the libraries for the graphics card, more than 1 GB. It only needs the NVIDIA driver from the operating system. Leave it out if you use the processor.

## Models
They go in `models`, which isn't committed. The default one is about 3 GB:
```
python tool/download_model.py
```
Add the name of another model to get that one, like `base.en`, and set `AI_WHISPER_MODEL` to its directory.

## Protobuf
The Python code for the protos is generated into `src/cvc`. Generate it after cloning, and again whenever a `.proto` file changes, by running `apply` in a dev container terminal or `python tool/apply_proto.py` anywhere else. Pressing F5 does it too. You don't need `protoc`, it comes with `grpcio-tools`.

## Project layout
| Path | Purpose |
| --- | --- |
| `src/transcription_ai/__main__.py` | Loads the model and starts the server |
| `src/transcription_ai/config.py` | Loads the environment variables |
| `src/transcription_ai/service.py` | The request |
| `src/transcription_ai/speech.py` | Finds out when someone is talking, and splits that into utterances |
| `src/transcription_ai/whisper.py` | Turns utterances into text |
| `src/transcription_ai/log.py` | Logging |
| `src/cvc` | Generated from the protos. Not committed, don't edit it. |

## Libraries
Every library has to install from a wheel, so nothing has to be compiled.

- **Whisper:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper), which uses [CTranslate2](https://github.com/OpenNMT/CTranslate2). The wheels of whisper.cpp for Python don't support a graphics card.
- **Speech detection:** [Silero VAD](https://github.com/snakers4/silero-vad), which comes with faster-whisper. Runs on the processor.

## Configuration
| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_GRPC_PORT` | | Port to listen on. Required. |
| `AI_GRPC_IP` | | IP to listen on. All of them if it isn't set. |
| `AI_MAX_STREAMS` | 8 | How many streams can be open at once. Has to be higher than `MAX_RECORDINGS` of the transcription server, because a stream stays open for a moment after a recording is paused. |
| `AI_WHISPER_MODEL` | `models/large-v3` | Directory with the model |
| `AI_WHISPER_DEVICE` | `cuda` | `cuda` for an NVIDIA graphics card, or `cpu` |
| `AI_WHISPER_DEVICE_INDEX` | 0 | Which graphics card, if there is more than one. The numbers can be different from the ones in `nvidia-smi`, unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set. |
| `AI_WHISPER_COMPUTE_TYPE` | `int8_float16`, or `int8` on the processor | How exact it calculates. See [Speed](#speed). |
| `AI_LANGUAGE` | `en` | Language that is spoken. `auto` detects it for every utterance. |

## How it works
| Service | Request | What it does |
| --- | --- | --- |
| `TranscriptionBackend` | `TranscribeStream` | The client streams audio, and gets text back while it's still sending. When it stops sending, the rest is transcribed, and then the stream ends. |

Only the transcription server uses it. It's in `local-dev/proto/cvc/transcription/backend`, which the app can't use. It has a request in Bruno, in the `ai` folder.

1. **Splitting:** Whisper can't transcribe a stream, only pieces of at most 30 seconds. So the audio is split into utterances, which end when nobody talks for 0.7 seconds. Someone who talks for more than 25 seconds is cut off at the quietest moment. Silence and noise are never sent to Whisper, because it makes up text for those.
2. **Drafts:** While someone is talking, there is a new draft after every second of speech. It's made fast, and can still change completely.
3. **Final text:** When the utterance ends, it's transcribed again with more care. That doesn't change anymore.

- **One model:** All streams share it, so it's only in memory once. It does one thing at a time, and final text goes first. If it's busy, there are fewer drafts.
- **Too slow:** If a stream has 4 utterances waiting, it stops reading until there is room. Then the audio waits at the client, so nothing is lost here.
- **Lost audio:** Counts as silence, so the times stay right.

## Speed
Measured with large-v3 and `int8_float16` on the graphics card of a laptop, an RTX 3060 with 6 GB. Every stream had someone reading out loud almost all the time:
| Streams | Final text after the last word | Drafts are behind by |
| --- | --- | --- |
| 2 | 1.6 s, at most 2.3 s | 0.5 s, at most 1.4 s |
| 4 | 1.6 s, at most 2.4 s | 1.2 s, at most 2.3 s |

It used 1.7 GB of the memory of the graphics card. About half a second of the delay is waiting to be sure that they stopped talking. 3% to 6% of the words were different from the written text, which also counts other spellings like Mr and mister.

## Deploying
There is no login, and nothing is encrypted by itself. So before using it outside of development:
- [ ] A firewall only lets the transcription server connect. If both are on the same computer, use `127.0.0.1` like in `deploy/docker-compose.yaml`.
- [ ] The network between the two servers is trusted, or a proxy like [Caddy](https://caddyserver.com) does the TLS. Then set `AI_URL` on the transcription server to the `https` URL.

It needs a computer with an NVIDIA graphics card, the NVIDIA driver, Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Clone this repo with its submodules and download the model:
```
docker compose -f deploy/docker-compose.yaml build
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD:/app/repo" --entrypoint python transcription-ai-transcription-ai /app/repo/tool/download_model.py
docker compose -f deploy/docker-compose.yaml up -d
```
It starts again with the computer, or when it stops. Loading the model takes a few seconds.

If there is more than one graphics card, set `device_ids` in `deploy/docker-compose.yaml` to the one it should use. `nvidia-smi -L` lists them. The UUID is safer than the number, which can change.

| To | Run |
| --- | --- |
| Read the log | `docker compose -f deploy/docker-compose.yaml logs -f` |
| Update it | `git pull --recurse-submodules`, then `docker compose -f deploy/docker-compose.yaml up -d --build` |

## Tests
```
python -m pytest
```
They use a fake Whisper, so they don't need a model or a graphics card.

## Known limitations
- It doesn't know who is talking.
- Names of medicine and animals can be wrong. Whisper only knows the ones that are common.
- If two people talk at the same time, it often only hears one of them.
