"""Prefill profiling on one T4. Each test runs in its own subprocess. Results -> /kaggle/working/prof.jsonl"""
import json, os, subprocess, sys, time

W = "/kaggle/working"
M = "/tmp/models"


def log(**kw):
    print("LOG " + json.dumps(kw), flush=True)
    open(f"{W}/prof.jsonl", "a").write(json.dumps(kw) + "\n")


def sh(cmd, timeout=1500, env=None):
    t = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        log(step="timeout", cmd=cmd[:200], out=str(e.stdout)[-3000:]); subprocess.run("pkill -9 -f prefill.py; pkill -9 -f gemm.py", shell=True); return None
    log(step="sh", cmd=cmd[:200], rc=p.returncode, secs=round(time.time() - t, 1), out=p.stdout[-6000:], err=p.stderr[-2500:])
    return p


GEMM = r'''
import torch, time, subprocess
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
res = {}
for M in (16, 256, 2048, 8192):
    for (K, N) in ((4096, 12288), (4096, 24576), (12288, 4096)):
        a = torch.randn(M, K, device="cuda", dtype=torch.half); b = torch.randn(K, N, device="cuda", dtype=torch.half)
        for _ in range(5): a @ b
        torch.cuda.synchronize(); n = 50 if M <= 2048 else 20; t = time.time()
        for _ in range(n): a @ b
        torch.cuda.synchronize(); dt = (time.time() - t) / n
        res[f"{M}x{K}x{N}"] = round(2 * M * K * N / dt / 1e12, 2)
print("GEMM_TFLOPS", res)
# sustained: 20 s of big GEMMs, sample clocks/power
a = torch.randn(8192, 4096, device="cuda", dtype=torch.half); b = torch.randn(4096, 12288, device="cuda", dtype=torch.half)
t = time.time(); k = 0
import os, signal
p = subprocess.Popen("exec nvidia-smi --query-gpu=index,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -l 2 -i 0 > /kaggle/working/clocks.csv", shell=True, start_new_session=True)
while time.time() - t < 20:
    a @ b; k += 1
torch.cuda.synchronize(); dt = time.time() - t
os.killpg(p.pid, signal.SIGKILL); print("SUSTAINED_TFLOPS", round(2 * 8192 * 4096 * 12288 * k / dt / 1e12, 2)); print("CLOCKS", open("/kaggle/working/clocks.csv").read()[-800:])
'''

PREFILL = r'''
import os, sys, time, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
model, mnbt, attn, prof = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
kw = dict(model=model, dtype="half", max_model_len=8192, gpu_memory_utilization=0.90, max_num_batched_tokens=mnbt,
          enforce_eager=prof, enable_prefix_caching=False)
if attn != "default":
    kw["attention_config"] = {"backend": attn}
llm = LLM(**kw)
import random
rng = random.Random(0)
tok = llm.get_tokenizer()
def prompts(n, L):
    return [{"prompt_token_ids": [rng.randrange(1000, 30000) for _ in range(L)]} for _ in range(n)]
sp = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True)
llm.generate(prompts(2, 3500), sp)  # warmup
N = 12
t = time.time(); llm.generate(prompts(N, 3500), sp); dt = time.time() - t
print("PREFILL_TOK_S", json.dumps({"model": model, "mnbt": mnbt, "attn": attn, "tok_s": round(N * 3500 / dt, 1), "secs": round(dt, 2)}))
# decode speed at batch 32 with 1500-token context
spd = SamplingParams(max_tokens=128, temperature=0, ignore_eos=True)
t = time.time(); o = llm.generate(prompts(32, 1500), spd); dt = time.time() - t
print("BATCH32_E2E", json.dumps({"secs": round(dt, 2), "out_tok_s": round(32 * 128 / dt, 1)}))
if prof:
    import torch
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        llm.generate(prompts(4, 3500), sp)
    print("PROFILE_PREFILL\n" + p.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        llm.generate(prompts(32, 1500), SamplingParams(max_tokens=16, temperature=0, ignore_eos=True))
    print("PROFILE_MIXED\n" + p.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
'''


def main():
    open(f"{W}/gemm.py", "w").write(GEMM)
    open(f"{W}/prefill.py", "w").write(PREFILL)
    sh("pip install -q vllm==0.34.0 2>&1 | tail -2")
    pat = "allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*','*.model','*.jinja']"
    sh(f"python -c \"from huggingface_hub import snapshot_download as s; s('JunHowie/Qwen3-8B-GPTQ-Int8', revision='e131f54dea2ba1f99bbee218f75548ed00646cb9', local_dir='{M}/int8', {pat})\"")
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    sh(f"python {W}/gemm.py", env=env0)
    # profile once (eager), then timing sweeps (cuda graphs on)
    sh(f"python {W}/prefill.py {M}/int8 2048 default 1", env=env0)
    for mnbt in (2048, 8192):
        for attn in ("default", "FLEX_ATTENTION"):
            sh(f"python {W}/prefill.py {M}/int8 {mnbt} {attn} 0", env=env0)
    log(step="done")


if __name__ == "__main__":
    main()
