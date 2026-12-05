#!/usr/bin/env bash
# Baseline for the bonus model: Qwen3-30B-A3B, official GPTQ-Int4, split across both T4 with tensor parallel, engine defaults otherwise.
# Clean Kaggle notebook with GPU T4 x2:  bash serve_baseline_30b.sh   -> http://localhost:8000, model name qwen3-30b-a3b
set -euo pipefail
PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/Qwen3-30B-A3B-GPTQ-Int4}"

pip install -q "vllm==0.34.0"
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-30B-A3B-GPTQ-Int4", revision="9b534e4318b7ebc3c961a839f13eb18b1833f441", local_dir="$MODEL_DIR",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
PY
exec vllm serve "$MODEL_DIR" --served-model-name qwen3-30b-a3b --tensor-parallel-size 2 --dtype half \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --port "$PORT"
