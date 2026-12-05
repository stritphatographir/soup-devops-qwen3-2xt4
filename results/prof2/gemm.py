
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
