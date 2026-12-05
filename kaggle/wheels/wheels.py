import subprocess, time
t = time.time()
p = subprocess.run("python -V; pip download -q vllm==0.34.0 aiohttp pyarrow -d /kaggle/working/wheels 2>&1 | tail -5; du -sh /kaggle/working/wheels; ls /kaggle/working/wheels | wc -l",
                   shell=True, capture_output=True, text=True)
print(p.stdout, p.stderr, "secs", round(time.time() - t), flush=True)
