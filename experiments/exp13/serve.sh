#!/usr/bin/env bash
# Serve the pinned EXP13 summarizer on localhost. Ctrl-C stops the container.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
model_dir="$root/tmp/artifacts/exp13/models"
model=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
revision=1e1094e82febb22ad75c2802fc1cbc94c74f8481
sha=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
mkdir -p "$model_dir"
cd "$model_dir"
if [[ ! -f "$model" ]]; then
    curl -fL --retry 3 -C - -o "$model.part" \
        "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/$revision/$model"
    sha256sum -c <<< "$sha  $model.part"
    mv "$model.part" "$model"
else
    sha256sum -c <<< "$sha  $model"
fi

image=ghcr.io/ggml-org/llama.cpp:server
gpu=()
layers=0
parallel=${EXP13_PARALLEL:-8}
context=${EXP13_CONTEXT:-3072}
if [[ ! $parallel =~ ^[1-9][0-9]*$ ]]; then
    echo 'EXP13_PARALLEL must be a positive number of concurrent requests.' >&2
    exit 2
fi
if [[ ! $context =~ ^[1-9][0-9]*$ ]]; then
    echo 'EXP13_CONTEXT must be a positive token count per request.' >&2
    exit 2
fi
if nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
    image=ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:c94503b4e7839fcacebc7fd04b7cef66376dc15a38e50e221e73871241a12982
    gpu=(--gpus all)
    layers=99
fi
exec docker run --rm --name competition2-exp13-profiles "${gpu[@]}" \
    -p 127.0.0.1:18013:8080 -v "$model_dir:/models:ro,Z" "$image" \
    --model "/models/$model" --alias "${model%.gguf}" --host 0.0.0.0 --port 8080 \
    --ctx-size "$((context * parallel))" --parallel "$parallel" --n-gpu-layers "$layers" --cont-batching
