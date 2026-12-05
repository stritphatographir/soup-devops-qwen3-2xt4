#!/usr/bin/env bash
# Baseline server: Qwen3-8B in fp16, split across both T4 with tensor parallel, engine defaults otherwise.
# Clean Kaggle notebook with GPU T4 x2:  bash serve_baseline.sh   -> http://localhost:8000
set -euo pipefail
PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/Qwen3-8B}"

pip install -q "vllm==0.34.0"
python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_dir="$MODEL_DIR",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
EOF
exec vllm serve "$MODEL_DIR" --served-model-name qwen3-8b --tensor-parallel-size 2 --dtype half --port "$PORT"
