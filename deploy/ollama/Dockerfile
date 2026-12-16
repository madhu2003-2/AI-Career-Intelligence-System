FROM ollama/ollama:0.40.22 AS upstream
FROM ubuntu:24.04

# Copy the CPU runner, shared libraries, and license files. GPU backends are
# stored in their own directories in the upstream image.
COPY --from=upstream /usr/bin/ollama /usr/bin/ollama
COPY --from=upstream /usr/lib/ollama/llama-server /usr/lib/ollama/llama-server
COPY --from=upstream /usr/lib/ollama/*.so* /usr/lib/ollama/
COPY --from=upstream /usr/lib/ollama/*LICENSE /usr/lib/ollama/

ENV OLLAMA_MODELS=/models \
    OLLAMA_NO_CLOUD=1 \
    OLLAMA_CONTEXT_LENGTH=2048 \
    OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_NUM_PARALLEL=1 \
    OLLAMA_KEEP_ALIVE=2m \
    OLLAMA_MAX_QUEUE=8 \
    OLLAMA_VULKAN=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libopenblas0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 ollama \
    && install -d -o ollama -g ollama /models

USER ollama
COPY pull-model.sh /usr/local/bin/pull-model.sh
RUN sh /usr/local/bin/pull-model.sh

ENV OLLAMA_HOST=[::]:11434 \
    OLLAMA_FLASH_ATTENTION=1 \
    OLLAMA_KV_CACHE_TYPE=q8_0
EXPOSE 11434
ENTRYPOINT ["/usr/bin/ollama"]
CMD ["serve"]
