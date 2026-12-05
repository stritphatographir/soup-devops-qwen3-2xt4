import glob, json, os, subprocess, sys, time, urllib.request
T = os.path.dirname(glob.glob("/kaggle/input/**/serve.py", recursive=True)[0]); W = "/kaggle/working"
def log(**k): print("LOG "+json.dumps(k), flush=True); open(f"{W}/hq.jsonl","a").write(json.dumps(k)+"\n")
def healthy():
    try: urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2); return True
    except Exception: return False
def quality(tag):
    for seed in (1, 2):
        p = subprocess.run(f"cd {W} && python {T}/quality.py --split hidden --seed {seed} --out {W}/q_{tag}_{seed}.json", shell=True, capture_output=True, text=True)
        log(tag=tag, seed=seed, res=[l for l in p.stdout.splitlines() if "quality_acc" in l], err=p.stderr[-500:])
def stop():
    os.system("pkill -9 -f 'vllm serve'; pkill -9 -f router.py; pkill -9 -f VLLM; sleep 5")
    for p in subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.split():
        try: os.kill(int(p), 9)
        except Exception: pass
    time.sleep(10)
CAND = '--preset 8b --engine-args=\'--max-num-seqs 64 --compilation-config.max_cudagraph_capture_size 128\' --spec-json \'{"model": "/tmp/models/eagle3", "num_speculative_tokens": 3, "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 4096, 0]], "attention_backend": "TRITON_ATTN"}\''
overlay = subprocess.run(f"python -c 'import sys; sys.argv=[\"x\"]; sys.path.insert(0, \"{T}\"); import serve; serve.install()'", shell=True); log(step='install', rc=overlay.returncode)
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_dir="/tmp/models/Qwen3-8B",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"], max_workers=16)
e = subprocess.Popen("vllm serve /tmp/models/Qwen3-8B --served-model-name qwen3-8b --tensor-parallel-size 2 --dtype half --port 8000",
                     shell=True, stdout=open(f"{W}/engine_base.log","w"), stderr=subprocess.STDOUT, start_new_session=True)
while not healthy():
    if e.poll() is not None: log(step="base_fail"); sys.exit(1)
    time.sleep(3)
log(step="base_ready"); quality("base"); log(step="done")
