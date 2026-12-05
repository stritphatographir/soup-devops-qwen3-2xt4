"""Build a site-packages overlay for vLLM 0.34.0 on the Kaggle GPU image (replaces pip install at start)."""
import glob, json, os, subprocess, sys, time
SP = [p for p in sys.path if p.endswith("dist-packages") and p.startswith("/usr/local")][0]
DIRS = [SP, "/usr/local/bin"]
W = "/kaggle/working"
def snap():
    return {d: {e: os.stat(os.path.join(d, e)).st_mtime for e in os.listdir(d)} for d in DIRS}
before = snap(); t0 = time.time(); time.sleep(2)
whl = glob.glob("/kaggle/input/**/vllm-0.34.0-*.whl", recursive=True)[0]
p = subprocess.run(f"pip install -q --no-index --find-links {os.path.dirname(whl)} vllm==0.34.0 aiohttp pyarrow", shell=True, capture_output=True, text=True)
print("pip rc", p.returncode, "secs", round(time.time() - t0), p.stderr[-800:], flush=True)
after = snap()
added = [os.path.join(d, e) for d in DIRS for e, m in after[d].items() if e not in before[d] or m > t0]
removed = [os.path.join(d, e) for d in DIRS for e in before[d] if e not in after[d]]
json.dump({"site_packages": SP, "added": added, "removed": removed, "python": sys.version}, open(f"{W}/overlay_manifest.json", "w"), indent=1)
print(len(added), "added", len(removed), "removed", flush=True)
t = time.time()
subprocess.run(f"tar cf {W}/overlay.tar " + " ".join(sorted(added)), shell=True)
print("tar secs", round(time.time() - t), subprocess.run(f"ls -la {W}/overlay.tar", shell=True, capture_output=True, text=True).stdout, flush=True)
print(subprocess.run("python -c 'import vllm,torch,flashinfer;print(vllm.__version__,torch.__version__,flashinfer.__version__)'", shell=True, capture_output=True, text=True).stdout)
