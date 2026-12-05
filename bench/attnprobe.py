"""Attention backends on T4: standalone kernel timings + vLLM prefill with FlashInfer gate patched to allow SM75."""
import json, os, subprocess, time

W = "/kaggle/working"
M = "/tmp/models"


def log(**kw):
    print("LOG " + json.dumps(kw), flush=True)
    open(f"{W}/attn.jsonl", "a").write(json.dumps(kw) + "\n")


def sh(cmd, timeout=1500, env=None):
    t = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        log(step="timeout", cmd=cmd[:200]); subprocess.run("pkill -9 -f kprobe.py; pkill -9 -f prefill.py", shell=True); return None
    log(step="sh", cmd=cmd[:200], rc=p.returncode, secs=round(time.time() - t, 1), out=p.stdout[-5000:], err=p.stderr[-3000:])
    return p


KPROBE = r'''
import torch, time, math
torch.manual_seed(0)
dev = "cuda"
def bench(fn, n=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t) / n
# one layer of Qwen3-8B on one card (no TP): 32 q heads, 8 kv heads, d=128; prefill L tokens causal
for L in (2048, 3500):
    q = torch.randn(1, 32, L, 128, device=dev, dtype=torch.half)
    k = torch.randn(1, 8, L, 128, device=dev, dtype=torch.half)
    v = torch.randn(1, 8, L, 128, device=dev, dtype=torch.half)
    kk, vv = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    res = {}
    for name, be in (("mem_eff", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)):
        try:
            with sdpa_kernel(be):
                res[name] = round(bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, kk, vv, is_causal=True)) * 1000, 2)
        except Exception as e:
            res[name] = repr(e)[:120]
    try:
        import flashinfer
        qf = q[0].transpose(0, 1).contiguous(); kf = k[0].transpose(0, 1).contiguous(); vf = v[0].transpose(0, 1).contiguous()
        res["flashinfer_ver"] = flashinfer.__version__
        res["flashinfer"] = round(bench(lambda: flashinfer.single_prefill_with_kv_cache(qf, kf, vf, causal=True)) * 1000, 2)
    except Exception as e:
        res["flashinfer"] = repr(e)[-300:]
    flops = 4 * 32 * 128 * L * L / 2
    res["tflops_at_1ms"] = round(flops / 1e-3 / 1e12, 2)
    print("KPROBE", L, res, flush=True)
'''


def fix_libcuda():
    import ctypes, tempfile
    ctypes.CDLL("libcuda.so.1")
    path = None
    for line in open("/proc/self/maps"):
        f = line.split(maxsplit=5)
        if len(f) == 6 and os.path.basename(f[5].strip()).startswith("libcuda.so"):
            path = os.path.realpath(f[5].strip()); break
    d = tempfile.mkdtemp()
    os.symlink(path, f"{d}/libcuda.so")
    os.environ["LIBRARY_PATH"] = d + (":" + os.environ["LIBRARY_PATH"] if os.environ.get("LIBRARY_PATH") else "")
    log(step="libcuda", path=path, link_dir=d)


def main():
    open(f"{W}/kprobe.py", "w").write(KPROBE)
    sh("pip install -q vllm==0.34.0 2>&1 | tail -2")
    fix_libcuda()
    sh("which nvcc; nvcc --version; ls /usr/local/ | head; pip list 2>/dev/null | grep -iE 'flashinfer|nvidia-cuda|cuda-toolkit|torch '")
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    sh(f"python {W}/kprobe.py", env=env0, timeout=1200)
    # patch vLLM FlashInfer capability gate 8.0 -> 7.5
    sh("F=$(python -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')/v1/attention/backends/flashinfer.py; "
       "grep -n 'DeviceCapability(8, 0)' $F; sed -i 's/capability >= DeviceCapability(8, 0)/capability >= DeviceCapability(7, 5)/' $F; "
       "grep -n 'DeviceCapability(7, 5)' $F; sed -n 680,690p $F")
    pat = "allow_patterns=['*.json','*.safetensors','*.txt','tokenizer*','*.model','*.jinja']"
    sh(f"python -c \"from huggingface_hub import snapshot_download as s; s('JunHowie/Qwen3-8B-GPTQ-Int8', revision='e131f54dea2ba1f99bbee218f75548ed00646cb9', local_dir='{M}/int8', {pat})\"")
    pre = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prefill.py")).read() if os.path.exists("prefill.py") else None
    import glob
    src = (glob.glob("/kaggle/input/**/prefill.py", recursive=True) or [None])[0]
    if src:
        sh(f"cp {src} {W}/prefill.py")
    tools = os.path.dirname(src) if src else "."
    sh(f"mkdir -p /tmp/attn_plugin && cp {tools}/turing_attn.py /tmp/attn_plugin/ && cp {tools}/turing_pyproject.toml /tmp/attn_plugin/pyproject.toml && pip install -q --no-deps /tmp/attn_plugin 2>&1 | tail -2")
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    envns = dict(env0, VLLM_USE_FLASHINFER_SAMPLER="0")
    sh(f"python {W}/prefill.py {M}/int8 2048 FLASHINFER 1", env=env0, timeout=1500)
    sh(f"python {W}/prefill.py {M}/int8 2048 CUSTOM 1", env=envns, timeout=1500)
    sh(f"python {W}/prefill.py {M}/int8 2048 TRITON_ATTN 0", env=envns, timeout=1500)
    sh("du -sh /root/.cache/flashinfer; ls /root/.cache/flashinfer/*/75/cached_ops | head -30; tar czf /kaggle/working/fi_cache.tgz -C /root/.cache flashinfer")
    log(step="done")


if __name__ == "__main__":
    main()
