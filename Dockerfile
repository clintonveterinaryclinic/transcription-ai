FROM    python:3.13-slim-trixie AS build
WORKDIR /build
COPY    .   .
RUN     pip install --no-cache-dir --root-user-action=ignore grpcio-tools==1.86.1 && \
        python tool/apply_proto.py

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
