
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
