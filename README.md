# Transcription AI
Turns speech into text for the [transcription server](https://github.com/clintonveterinaryclinic/transcription-server), while someone is still talking. Also answers questions about it. Written in Python, with [Whisper](https://github.com/openai/whisper) large-v3, an [LLM](#llm-and-decision-model), and a decision model, on one or more NVIDIA graphics cards.

It's stateless: it gets audio, a chat, or questions, sends back text and answers, and saves none of it. It never logs what is said, asked, or answered. It doesn't connect to other computers. onnxruntime sends usage data to Microsoft by default, which is turned off in `src/transcription_ai/__init__.py`.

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

The service doesn't look for models or keep a list of them. Each one has a setting with its path, which is read when the service starts:

| Model | Setting | Without it |
| --- | --- | --- |
| Whisper | `AI_WHISPER_MODEL`, a directory | Uses `models/large-v3`. If that isn't there, the service doesn't start. |
| LLM | `AI_LLM_MODEL`, a `.gguf` file | Chats don't work |
| Decision model | `AI_DECISION_MODEL`, a `.gguf` file | Question trees don't work |

A path that doesn't start with `/` is relative to the directory that the service is started from, not to where its program is. So use full paths outside of development.

### LLM and decision model
They run in [llama.cpp](https://github.com/ggml-org/llama.cpp), so nothing has to be compiled. This service starts and stops its program `llama-server` by itself. Without one of them, everything else still works.

| Name | What it does | Size |
| --- | --- | --- |
| `qwen3.5-9b` | LLM for a graphics card with 10 GB, like the RTX 3080. Not tried yet. | 5.7 GB |
| `qwen3.5-4b` | LLM for a laptop | 2.7 GB |
| `strands-decider-2b-v1` | Decision model, picks one of the options of a question | 2 GB |

The decision model is [Strands Decider](https://github.com/strands-labs/strands-decider) v1 from AWS, with the Apache 2.0 license. The file is a conversion for llama.cpp that someone else made, so the download tool always gets the version that we picked. `head.safetensors` has to stay next to it.

To use them, download a build of llama.cpp with CUDA from its [releases](https://github.com/ggml-org/llama.cpp/releases), and the models:
```
python tool/download_model.py qwen3.5-4b
python tool/download_model.py strands-decider-2b-v1
```
Then start this service with:
```
AI_LLAMA_SERVER=/path/to/llama-server
AI_LLM_MODEL=models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf
AI_DECISION_MODEL=models/strands-decider-2b-v1/strands-decider-2B-qwen3.5-v1-2610-Q8_0.gguf
```

## Protobuf
The Python code for the protos is generated into `src/cvc`. Generate it after cloning, and again whenever a `.proto` file changes, by running `apply` in a dev container terminal or `python tool/apply_proto.py` anywhere else. Pressing F5 does it too. You don't need `protoc`, it comes with `grpcio-tools`.

## Project layout
| Path | Purpose |
| --- | --- |
| `src/transcription_ai/__main__.py` | Finds the models and starts the server |
| `src/transcription_ai/config.py` | Loads the environment variables |
| `src/transcription_ai/service.py` | The request for transcribing |
| `src/transcription_ai/chat.py` | The request for chats, and the instructions for the LLM |
| `src/transcription_ai/llm.py` | Asks the LLM for the answer in a chat |
| `src/transcription_ai/exam.py` | The request for analyses, and the instructions for the open questions |
| `src/transcription_ai/decision.py` | Asks the decision model |
| `src/transcription_ai/scheduler.py` | Decides which model is on which graphics card |
| `src/transcription_ai/cards.py` | Finds the graphics cards, and how much of their memory is free |
| `src/transcription_ai/llama.py` | Starts and stops llama.cpp |
| `src/transcription_ai/weights.py` | Keeps the files of the models in the RAM |
| `src/transcription_ai/speech.py` | Finds out when someone is talking, and splits that into utterances |
| `src/transcription_ai/whisper.py` | Turns utterances into text |
| `src/transcription_ai/log.py` | Logging |
| `src/cvc` | Generated from the protos. Not committed, don't edit it. |

## Libraries
Every library has to install from a wheel, so nothing has to be compiled.

- **Whisper:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper), which uses [CTranslate2](https://github.com/OpenNMT/CTranslate2). The wheels of whisper.cpp for Python don't support a graphics card.
- **LLM and decision model:** llama.cpp over HTTP, with [httpx2](https://pypi.org/project/httpx2/). The official program for the decision model needs PyTorch and more than twice the memory.
- **Graphics cards:** [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/), which asks the NVIDIA driver.
- **Speech detection:** [Silero VAD](https://github.com/snakers4/silero-vad), which comes with faster-whisper. Runs on the processor.

## Configuration
| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_GRPC_PORT` | | Port to listen on. Required. |
| `AI_GRPC_IP` | | IP to listen on. All of them if it isn't set. |
| `AI_MAX_STREAMS` | 8 | How many streams can be open at once. Has to be higher than `MAX_RECORDINGS` of the transcription server, because a stream stays open for a moment after a recording is paused. |
| `AI_WHISPER_MODEL` | `models/large-v3` | Directory with the model |
| `AI_WHISPER_DEVICE` | `cuda` | `cuda` for an NVIDIA graphics card, or `cpu` |
| `AI_WHISPER_COMPUTE_TYPE` | `int8_float16`, or `int8` on the processor | How exact it calculates. See [Speed](#speed). |
| `AI_LANGUAGE` | `en` | Language that is spoken. `auto` detects it for every utterance. |
| `AI_WHISPER_KEEP_SECONDS` | 15 | How long Whisper stays on the graphics card after the last stream, if something else needs the memory |
| `AI_LLAMA_SERVER` | `llama-server` | The program of llama.cpp. A path, or a name to look for in `PATH`. The [built](#building) service has its own one. |
| `AI_LLM_MODEL` | | File with the LLM. Without it, there are no chats, and analyses with open questions fail. |
| `AI_LLM_CONTEXT` | 32768 | How long everything that the LLM answers at the same time can be together, in tokens. An hour of talking is about 12,000. More needs more memory. |
| `AI_DECISION_MODEL` | | File with the decision model. Without it, analyses with other questions than open ones fail. |
| `AI_LOCK_MODELS` | `false` | `true` keeps the files of the LLM and the decision model in the RAM, see [Graphics cards](#graphics-cards) |
| `AI_MAX_CHATS` | 20 | How many chats can be open at once, also the ones that wait for their turn. The same number of analyses can be open besides those. |
| `AI_GPU_EXCLUDE` | | Graphics cards to leave alone, with commas in between. Their number or UUID from `nvidia-smi -L`. |
| `AI_GPU_MARGIN_MB` | 200 | How much memory the LLM and the decision model leave free on every graphics card, in MiB |

## How it works
| Service | Request | What it does |
| --- | --- | --- |
| `TranscriptionBackend` | `TranscribeStream` | The client streams audio, and gets text back while it's still sending. When it stops sending, the rest is transcribed, and then the stream ends. |
| `ChatBackend` | `Chat` | Gets a whole chat, and streams the answer while it's being written |
| `AnalysisBackend` | `Analyze` | Gets a transcription and the questions of a question tree, and streams the answers as soon as they are known |

Only the transcription server uses them. They are in `local-dev/proto/cvc/transcription/backend`, which the app can't use. They have requests in Bruno, in the `ai` folder.

### Transcribing
1. **Splitting:** Whisper can't transcribe a stream, only pieces of at most 30 seconds. So the audio is split into utterances, which end when nobody talks for 0.7 seconds. Someone who talks for more than 25 seconds is cut off at the quietest moment. Silence and noise are never sent to Whisper, because it makes up text for those.
2. **Drafts:** While someone is talking, there is a new draft after every second of speech. It's made fast, and can still change completely.
3. **Final text:** When the utterance ends, it's transcribed again with more care. That doesn't change anymore.

- **One model:** All streams share it, so it's only in memory once. It does one thing at a time, and final text goes first. If it's busy, there are fewer drafts.
- **Too slow:** If a stream has 4 utterances waiting, it stops reading until there is room. Then the audio waits at the client, so nothing is lost here.
- **Lost audio:** Counts as silence, so the times stay right.

### Chats
The transcription server sends all of the chat every time: the transcription, what the user wants the AI to know, and every message and answer. This service adds the instructions, and asks the LLM.

- **Instructions:** Only use what is in the transcription, say so if something isn't in there, and don't make anything up. Answers are plain text without Markdown, so they can be pasted into a medical note. They are in `src/transcription_ai/chat.py`. **It can still be wrong.**
- **No thinking:** Qwen can think before it answers, which is turned off because it takes a lot longer.
- **Too long:** If the chat doesn't fit in the context of the model, it ends with `OUT_OF_RANGE`. An answer stops after 2048 tokens, about 1500 words, and then says that the rest is missing.
- **Stopping:** If the transcription server leaves, the LLM stops writing.
- **Making room:** If transcribing needs the memory, the answer stops, and later goes on where it was.

### Analyses
Reading the transcription is what takes long, not answering. So as much as possible is asked at once:
1. **Questions with options** go to the decision model, all of them at the same time. Also the ones that follow an answer that isn't known yet. The ones that turn out not to apply are left out.
2. **Open questions that always apply** go to the LLM at the same time, up to 20 in one request.
3. **Open questions that follow an answer** are asked when all options are picked, also together.

- **Known answers:** The transcription server can send answers that are there already, for example because someone corrected them. Those questions aren't asked again, and neither are the ones that can't apply because of them. If nothing is left to ask, no model is used.
- **Not mentioned:** The decision model always has this as an extra option, and the LLM can leave out an answer. So they don't have to guess. **They can still be wrong.**
- **Confidence:** How likely the picked option is according to the decision model, from 0 to 1.
- **Follow-ups:** The model gets to know what a question follows, because "What breed?" isn't clear without "What kind of animal is it? Dog."
- **Long transcriptions:** The decision model can only read 4096 tokens at once, about 20 minutes of talking. Longer ones are read in parts that overlap a bit. The answer comes from the parts that mention it, and it's less sure if they disagree. The LLM gets everything at once, and if that doesn't fit it ends with `OUT_OF_RANGE`.
- **Making room:** If transcribing needs the memory, it goes on later. Decisions that were already made aren't made again.

### Graphics cards
The scheduler finds the graphics cards by itself, and decides where each model goes. If there is room for everything, nothing ever moves.

- **Transcribing goes first:** If Whisper needs memory, the LLM or the decision model is stopped right away, also in the middle of a request. Those requests wait, and are done again. The audio waits while Whisper is loading, so nothing is lost.
- **Nobody is recording:** Whisper stays where it is until another model needs the room. Then its weights go to the memory of the computer, where they are ready to come back. It stays for `AI_WHISPER_KEEP_SECONDS` first, because recordings are often paused for a moment.
- **Taking turns:** If the LLM and the decision model don't fit together, the one that is loaded finishes its requests first. If the other one waits for more than 20 seconds, there are no new requests before it had its turn.
- **More than one card:** The LLM and the decision model go on a card without Whisper if possible, so they don't slow it down.
- **Coming back:** The LLM and the decision model are loaded from their files again, which takes 1 to 2 seconds if those are still in the RAM. The operating system keeps them there until something else needs the room, and then it takes as long as the disk needs. `AI_LOCK_MODELS=true` always keeps them there. That needs as much RAM as the files are big, and a limit for locked memory that allows it (`ulimit -l`). If it isn't possible, or less than 3 GB would be left, there is a warning in the log and everything still works.
- **Problems:** If a model doesn't work on a card, it's tried somewhere else, and that card is left alone for a minute. If it doesn't fit on any card, it uses the processor, which is a lot slower.
- **Other programs:** Only memory that is really free is used. It asks llama.cpp how much a model needs, and measures it after loading. For Whisper it adds what transcribing needs on top of that.

The log says what moves where, and why.

## Not done yet
- How good the answers of the decision model are isn't known yet. It picked 8 of 8 right for one short, made-up visit.
- **The LLM adds things to longer notes that nobody said.** With `qwen3.5-4b`, 2 of 3 notes about that visit had something like "Rhythm regular", and one kept repeating itself. `qwen3.5-9b` wasn't tried yet.
- Never tried: more than one graphics card, many recordings and chats at once, and a recording of an hour.
- The LLM answered 9 open questions about a made-up visit correctly in 6 seconds, but wasn't tried with real transcriptions.
- `deploy/docker-compose.yaml` and the `Dockerfile` don't have llama.cpp or the settings for its models. See [Deploying](#deploying).

## Speed
Measured with large-v3 and `int8_float16` on the graphics card of a laptop, an RTX 3060 with 6 GB. Every stream had someone reading out loud almost all the time:
| Streams | Final text after the last word | Drafts are behind by |
| --- | --- | --- |
| 2 | 1.6 s, at most 2.3 s | 0.5 s, at most 1.4 s |
| 4 | 1.6 s, at most 2.4 s | 1.2 s, at most 2.3 s |

That was before the scheduler, and without the other models. About half a second of the delay is waiting to be sure that they stopped talking. 3% to 6% of the words were different from the written text, which also counts other spellings like Mr and mister.

On the same card, with the scheduler:
| | Memory | Speed |
| --- | --- | --- |
| Whisper large-v3 | 1.7 GB, and 2.1 GB while transcribing. Up to 3 GB if a text looks wrong and it tries again. | Loads in about 10 seconds when the service starts, and is back from the RAM in 0.5 seconds |
| `strands-decider-2b-v1` | 2.7 GB | Reads 4000 tokens in 0.6 seconds, and is back in about 1 second |
| `qwen3.5-4b` | 4 GB | Back in about 2 seconds |

Whisper and the decision model fit on that card together, and `qwen3.5-4b` takes turns with them. If a recording starts while the LLM is answering, the first text is there after about a second, and the answer goes on at the same place, on the processor.

## Building
```
make build
```
This makes the folder `dist/transcription-ai`, which has Python, every library, CUDA, and `llama-server`. The computer it runs on only needs the NVIDIA driver, and Debian trixie or something newer. Building only needs Docker, and downloads about 2 GB the first time. `make help` shows what else there is.

It's not a single file, because that would unpack 2 GB of CUDA libraries every time it starts. Keep the files in the folder together.

To run it all the time, see [Installing it as a service](#installing-it-as-a-service). The models aren't in the folder. To start it by hand, copy `models` to the computer too, and use full paths:
```
AI_GRPC_PORT=50051 AI_WHISPER_MODEL=/srv/models/large-v3 ./transcription-ai/transcription-ai
```
With `AI_LOCK_MODELS=true`, the limit for locked memory has to be high enough. The service already has that.

It uses the `llama-server` in its folder, unless `AI_LLAMA_SERVER` is set. For the other models, see [LLM and decision model](#llm-and-decision-model).

## Deploying
There is no login, and nothing is encrypted by itself. So before using it outside of development:
- [ ] A firewall only lets the transcription server connect. If both are on the same computer, use `127.0.0.1` like in `deploy/docker-compose.yaml`.
- [ ] The network between the two servers is trusted, or a proxy like [Caddy](https://caddyserver.com) does the TLS. Then set `AI_URL` on the transcription server to the `https` URL.

### Installing it as a service
This has everything, also chats and analyses. If it was built somewhere else, copy the `dist`, `deploy`, and `models` directories and the `Makefile` to the computer with the graphics card. Then run this from the directory that has them:
```
sudo make install
sudo make install-models
```
The program goes in `/opt/transcription-ai`, and the models in `/srv/models`. Check the settings in `/etc/transcription/transcription-ai.env`, then start it:
```
sudo systemctl start transcription-ai
```
From now on it starts with the computer, and again after 5 seconds if it stops. It listens on `127.0.0.1:50052`, because the transcription server uses 50051. Set `AI_URL` of the transcription server to `http://127.0.0.1:50052`.

| To | Run |
| --- | --- |
| Check that it's running | `systemctl status transcription-ai` |
| Read the log | `journalctl -u transcription-ai -f` |
| Use changes to the settings | `sudo systemctl restart transcription-ai` |
| Update it | `sudo make install` with the new version. It keeps your settings, and restarts the service if it's running. |
| Remove it | `sudo make uninstall`. It keeps the settings and the models. |

It runs as a temporary user that can't change any files. If you change what the service needs, also change `deploy/transcription-ai.service`.

### With Docker
> **Only transcribing works with Docker right now.** The image doesn't have `llama-server` yet, so there are no chats or analyses.

It needs a computer with an NVIDIA graphics card, the NVIDIA driver, Docker, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Clone this repo with its submodules and download the model:
```
docker compose -f deploy/docker-compose.yaml build
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v "$PWD:/app/repo" --entrypoint python transcription-ai-transcription-ai /app/repo/tool/download_model.py
docker compose -f deploy/docker-compose.yaml up -d
```
It starts again with the computer, or when it stops. Loading the model takes a few seconds.

If there is more than one graphics card, add the ones it can use to `device_ids` in `deploy/docker-compose.yaml`. `nvidia-smi -L` lists them. The UUID is safer than the number, which can change.

| To | Run |
| --- | --- |
| Read the log | `docker compose -f deploy/docker-compose.yaml logs -f` |
| Update it | `git pull --recurse-submodules`, then `docker compose -f deploy/docker-compose.yaml up -d --build` |

## Tests
```
make test
```
They use a fake Whisper, fake graphics cards, and a fake llama.cpp, so they don't need a model or a graphics card.

## Known limitations
- It doesn't know who is talking.
- Names of medicine and animals can be wrong. Whisper only knows the ones that are common.
- The LLM and the decision model can be wrong, or leave something out. Someone has to check the answers.
- Something that depends on two parts of a long transcription can be missed by the decision model, because it reads them separately.
- If two people talk at the same time, it often only hears one of them.
