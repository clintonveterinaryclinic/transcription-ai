FROM    python:3.13-slim-trixie AS build
WORKDIR /build
COPY    .   .
RUN     pip install --no-cache-dir --root-user-action=ignore grpcio-tools==1.86.1 && \
        python tool/apply_proto.py

# One folder with everything besides the models, for make build. The image doesn't use it.
FROM    python:3.13-slim-trixie AS pack
WORKDIR /build
RUN     apt-get update && \
        apt-get install -y --no-install-recommends binutils libgomp1
COPY    pyproject.toml .
RUN     mkdir src && \
        pip install --no-cache-dir --root-user-action=ignore --only-binary=:all: ".[cuda,build]" && \
        pip uninstall -y --root-user-action=ignore transcription-ai
# The version that was tested
ADD     --checksum=sha256:6b957dfd604038f21d3173ef71cf99f723b7f87168b056dab8a62518e65ee7f7 \
        https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-ubuntu-cuda-12.8-x64.tar.gz /llama.tar.gz
COPY    . .
RUN     python tool/build.py && \
        mkdir dist/transcription-ai/llama.cpp && \
        tar xzf /llama.tar.gz --no-same-owner --strip-components=1 -C dist/transcription-ai/llama.cpp && \
        cp -L /usr/lib/x86_64-linux-gnu/libgomp.so.1 dist/transcription-ai/llama.cpp/

FROM    scratch AS folder
COPY    --from=pack /build/dist /

# Actual image
FROM    python:3.13-slim-trixie
WORKDIR /app
# First, so changing the code doesn't download them again
COPY    pyproject.toml .
RUN     mkdir src && \
        pip install --no-cache-dir --root-user-action=ignore --only-binary=:all: ".[cuda]" && \
        pip uninstall -y --root-user-action=ignore transcription-ai
COPY    --from=build /build/src ./src
ENV     PYTHONPATH=/app/src PYTHONUNBUFFERED=1
USER    nobody
ENTRYPOINT [ "python", "-m", "transcription_ai" ]
