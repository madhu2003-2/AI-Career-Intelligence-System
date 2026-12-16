#!/bin/sh
set -eu

# Include the model in the image so a Railway restart needs no model download.
export OLLAMA_HOST=127.0.0.1:11434
HOME=$(mktemp -d)
export HOME
ollama serve >/tmp/ollama-build.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; rm -rf "$HOME"' EXIT

for attempt in $(seq 30); do
    if ollama list >/dev/null 2>&1; then
        ollama pull qwen3:0.6b
        exit 0
    fi
    sleep 1
done

cat /tmp/ollama-build.log >&2
exit 1
