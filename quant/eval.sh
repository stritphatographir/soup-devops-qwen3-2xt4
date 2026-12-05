#!/usr/bin/env bash
# Usage: bash quant/eval.sh CHECKPOINT NEW_RESULTS_DIRECTORY
set -euo pipefail
if [[ $# != 2 || ! -f "$1/config.json" ]]; then
    echo "Usage: $0 CHECKPOINT NEW_RESULTS_DIRECTORY" >&2
    exit 1
fi
checkpoint=$(realpath "$1")
kit=$(cd "$(dirname "$0")/../kit" && pwd)
out=$(realpath -m "$2")
mkdir -p "$(dirname "$out")"
mkdir "$out"
port=${PORT:-8073}
url="http://127.0.0.1:$port"
seed_a=17
seed_b=43
revision=b968826d9c46dd6066d109eabc6255188de91218
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLLM_BATCH_INVARIANT=0
pid=""
stop_server() {
    if [[ -n "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        for ((attempt=0; attempt<30; attempt++)); do
            kill -0 -- "-$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=""
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python - "$port" <<'PY'
import socket, sys
from importlib.metadata import version
if version("vllm") != "0.34.0":
    raise SystemExit("Activate the vLLM 0.34.0 evaluation environment")
with socket.socket() as s:
    s.bind(("127.0.0.1", int(sys.argv[1])))
PY

run_model() {
    local label=$1 model=$2
    shift 2
    local served="qwen3-8b-$label" log="$out/$label-server.log"
    setsid vllm serve "$model" --host 127.0.0.1 --port "$port" --served-model-name "$served" \
        --dtype half --tensor-parallel-size 1 --max-model-len 8192 --max-num-seqs 32 \
        --gpu-memory-utilization 0.88 --generation-config vllm --seed 0 --enforce-eager \
        "$@" >"$log" 2>&1 &
    pid=$!
    local deadline=$((SECONDS + 1800))
    until curl -fsS --max-time 2 "$url/v1/models" 2>/dev/null |
        python -c 'import sys,json; sys.exit(sys.argv[1] not in [x["id"] for x in json.load(sys.stdin)["data"]])' "$served" 2>/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -60 "$log" >&2
            return 1
        fi
        sleep 2
    done
    if [[ $label == mixed ]] && ! grep -Fq "MarlinLinearKernel for CompressedTensorsWNA16" "$log"; then
        echo "Missing compressed-tensors Marlin dispatch in $log" >&2
        return 1
    fi
    local client=(python "$kit/quality.py" --url "$url" --model "$served" --conc 32)
    "${client[@]}" --split public --out "$out/$label-public.json"
    for seed in "$seed_a" "$seed_b"; do
        "${client[@]}" --split hidden --counts 400,300,300 --seed "$seed" --out "$out/$label-hidden-$seed.json"
    done
    stop_server
}

run_model fp16 Qwen/Qwen3-8B --revision "$revision" --tokenizer-revision "$revision"
run_model mixed "$checkpoint" --linear-backend marlin

python - "$out" "$seed_a" "$seed_b" <<'PY' | tee "$out/comparison.txt"
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import variance

root = Path(sys.argv[1])
eligible = True
for split in ("public", *(f"hidden-{s}" for s in sys.argv[2:])):
    counts = {"gsm8k": 100, "cruxeval": 100, "triviaqa": 100}
    if split != "public":
        counts = {"gsm8k": 400, "cruxeval": 300, "triviaqa": 300}
    runs = []
    for name in ("fp16", "mixed"):
        report = json.loads((root / f"{name}-{split}.json").read_text())
        rows = report["items"]
        if Counter(r["source"] for r in rows) != counts or report["n"] != sum(counts.values()):
            raise SystemExit(f"Incomplete {name} {split}")
        if any(r["tail"].startswith("ERR ") for r in rows):
            raise SystemExit(f"Request failed in {name} {split}. Inspect the server log and rerun.")
        runs.append(rows)
    wins = losses = 0
    var_total = 0
    n = sum(counts.values())
    print(f"\n{split}  (candidate minus FP16)")
    for source, size in counts.items():
        changes = []
        for a, b in zip(*runs, strict=True):
            if a["source"] != b["source"]:
                raise SystemExit("Mismatched kit item order")
            if a["source"] == source:
                changes.append(int(b["ok"]) - int(a["ok"]))
        wins += changes.count(1)
        losses += changes.count(-1)
        var_total += (size / n) ** 2 * variance(changes) / size
        print(f"  {source}: {100 * sum(changes) / size:+.2f} pp, gained {changes.count(1)}, lost {changes.count(-1)}")
    base, mixed = (100 * sum(r["ok"] for r in rows) / n for rows in runs)
    delta = 100 * (wins - losses) / n
    margin = 1.96 * 100 * var_total**0.5
    print(f"  FP16 {base:.2f}%  mixed {mixed:.2f}%  delta {delta:+.2f} pp"
          f"  approximate paired 95% interval [{delta-margin:+.2f}, {delta+margin:+.2f}] pp")
    # Public contest floor, tighter experimental target on both hidden draws.
    limit = 3 if split == "public" else 1.5
    eligible &= 100 * (losses - wins) <= limit * n
print("\n" + ("Meets local point-estimate gates." if eligible else "Missed a local point-estimate gate. Keep INT8."))
sys.exit(0 if eligible else 2)
PY
