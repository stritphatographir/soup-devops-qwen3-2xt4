"""Kaggle probe: install engine, fetch weights, start engine configs one at a time, benchmark each, save JSON.

Runs as a Kaggle script kernel. Tools dataset is mounted under /kaggle/input/<slug>/.
Edit CONFIGS / BENCHES; everything is logged to /kaggle/working/probe_results.jsonl.
"""
import glob, json, os, signal, subprocess, sys, time, urllib.request

W = "/kaggle/working"
OUT = f"{W}/probe_results.jsonl"
TOOLS = os.path.dirname(os.path.abspath((glob.glob("/kaggle/input/**/bench.py", recursive=True) or ["./bench.py"])[0]))
KIT = os.path.dirname(os.path.abspath((glob.glob("/kaggle/input/**/quality.py", recursive=True) or ["./quality.py"])[0]))
T_START = time.time()
BUDGET_S = float(os.environ.get("PROBE_BUDGET_S", 3.3 * 3600))


def log(**kw):
    kw["t"] = round(time.time() - T_START, 1)
    print("LOG " + json.dumps(kw), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")


def sh(cmd, timeout=3600, check=False):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    tail = (p.stdout + p.stderr)[-3000:]
    log(step="sh", cmd=cmd[:300], rc=p.returncode, secs=round(time.time() - t, 1), tail=tail[-800:])
    if check and p.returncode:
        raise RuntimeError(cmd)
    return p


def wait_health(port, proc, timeout=1200):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            return True
        except Exception:
            time.sleep(3)
    return False


def run_config(cfg):
    name, port = cfg["name"], cfg.get("port", 8001)
    env = dict(os.environ, **cfg.get("env", {}))
    logf = open(f"{W}/server_{name}.log", "w")
    t = time.time()
    proc = subprocess.Popen(cfg["cmd"] + f" --port {port}", shell=True, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    ok = wait_health(port, proc)
    log(step="start", cfg=name, ok=ok, secs=round(time.time() - t, 1))
    if not ok:
        logf.flush()
        log(step="start_fail", cfg=name, tail=open(f"{W}/server_{name}.log").read()[-4000:])
        stop(proc, port)
        return
    for b in cfg["benches"]:
        if time.time() - T_START > BUDGET_S:
            log(step="budget_stop"); break
        if b == "quality":
            p = sh(f"cd {W} && python {KIT}/quality.py --url http://localhost:{port} --out {W}/quality_{name}.json", timeout=1800)
            log(step="quality", cfg=name, res=[l for l in p.stdout.splitlines() if "quality_acc" in l])
        else:
            p = sh(f"python {TOOLS}/bench.py --url http://localhost:{port} --tag {name} {b}", timeout=1800)
            res = [json.loads(l[6:]) for l in p.stdout.splitlines() if l.startswith("BENCH ")]
            log(step="bench", cfg=name, args=b, res=res[0] if res else None)
            if not res or not res[0].get("ok"):
                log(step="bench_failed_skip_config", cfg=name); break
    sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv")
    stop(proc, port)


def stop(proc, port):
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        t = time.time()
        while time.time() - t < wait:
            try:
                urllib.request.urlopen(f"http://localhost:{port}/health", timeout=1)
                time.sleep(2)
            except Exception:
                if proc.poll() is not None:
                    break
                time.sleep(1)
        else:
            continue
        break
    subprocess.run("pkill -9 -f 'vllm serve' ; sleep 5", shell=True)
    time.sleep(5)


def main():
    sh("find /kaggle/input -maxdepth 5 | head -30")
    plan = json.load(open(os.environ.get("PROBE_PLAN", f"{TOOLS}/plan.json")))
    sh("nvidia-smi; python -V; pip list 2>/dev/null | grep -iE 'torch|vllm|transformers'")
    for c in plan.get("setup", []):
        sh(c, timeout=2400)
    for cfg in plan["configs"]:
        if time.time() - T_START > BUDGET_S:
            log(step="budget_stop"); break
        try:
            run_config(cfg)
        except Exception as e:
            log(step="config_error", cfg=cfg["name"], err=repr(e))
    log(step="done")


if __name__ == "__main__":
    main()
