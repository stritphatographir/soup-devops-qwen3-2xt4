"""Kaggle full contest run: setup -> engines -> router -> quality -> loadgen -> score, with GPU util per scenario.

Config: RUN_CFG env or <tools>/run.json:
{"setup": [shell...], "engines": [{"name","cmd","env","port"}], "router": "<router args>" | null,
 "quality": true, "quality_args": "", "scenarios": "S3,S1,S2,S4", "loadgen_args": ""}
Outputs in /kaggle/working: fullrun.jsonl, quality.json, run.json, score.txt, gpu.csv, *.log
"""
import glob, json, os, subprocess, sys, threading, time, urllib.request

W = "/kaggle/working"
T0 = time.time()
RUN_NAME = "run_o"
TOOLS = os.path.dirname(os.path.abspath((glob.glob("/kaggle/input/**/fullrun.py", recursive=True) or ["./fullrun.py"])[0]))


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print("LOG " + json.dumps(kw), flush=True)
    with open(f"{W}/fullrun.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")


def sh(cmd, timeout=3600):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    log(step="sh", cmd=cmd[:300], rc=p.returncode, secs=round(time.time() - t, 1), tail=(p.stdout + p.stderr)[-1500:])
    return p


def healthy(port):
    try:
        urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
        return True
    except Exception:
        return False


def main():
    cfg = json.load(open(os.environ.get("RUN_CFG", f"{TOOLS}/{RUN_NAME}.json")))
    log(step="cfg", cfg=cfg)
    for c in cfg.get("setup", []):
        sh(c, timeout=2400)
    gpu = subprocess.Popen(f"nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 1 > {W}/gpu.csv",
                           shell=True)
    procs = []
    for e in cfg["engines"]:
        env = dict(os.environ, **e.get("env", {}))
        procs.append(subprocess.Popen(e["cmd"] + f" --port {e['port']}", shell=True, env=env,
                                      stdout=open(f"{W}/engine_{e['name']}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    while not all(healthy(e["port"]) for e in cfg["engines"]):
        if any(p.poll() is not None for p in procs) or time.time() - T0 > 3000:
            log(step="engine_fail", tails={e["name"]: open(f"{W}/engine_{e['name']}.log").read()[-3000:] for e in cfg["engines"]})
            return
        time.sleep(3)
    log(step="engines_ready")
    if cfg.get("router"):
        procs.append(subprocess.Popen(f"python {TOOLS}/router.py --port 8000 {cfg['router']}", shell=True,
                                      stdout=open(f"{W}/router.log", "w"), stderr=subprocess.STDOUT))
        while not healthy(8000):
            time.sleep(1)
    log(step="ready", secs=round(time.time() - T0, 1))
    if cfg.get("quality", True):
        p = sh(f"cd {W} && python {TOOLS}/quality.py --model {cfg.get('model_name', 'qwen3-8b')} --out {W}/quality.json {cfg.get('quality_args', '')}", timeout=2400)
        log(step="quality", res=[l for l in p.stdout.splitlines() if "quality_acc" in l])
    # loadgen with wall-clock stamps per scenario for GPU util
    marks = []
    lg = subprocess.Popen(f"cd {W} && python {TOOLS}/loadgen.py --model {cfg.get('model_name', 'qwen3-8b')} --out {W}/run.json --scenarios {cfg.get('scenarios', 'S3,S1,S2,S4')} "
                          f"{cfg.get('loadgen_args', '')}", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    for line in lg.stdout:
        out.append(line)
        print("LG " + line, end="", flush=True)
        if line.startswith("== "):
            marks.append((line.split()[1].rstrip(":"), time.time()))
        elif line.strip().startswith(tuple(f"S{i}:" for i in range(1, 5))):
            marks.append((line.split()[0].rstrip(":") + "_end", time.time()))
    lg.wait()
    log(step="loadgen", rc=lg.returncode, tail="".join(out[-20:]))
    gpu.terminate()
    # per-scenario mean util by GPU
    rows = []
    for l in open(f"{W}/gpu.csv"):
        try:
            ts, idx, util, mem = [x.strip() for x in l.split(",")]
            rows.append((time.mktime(time.strptime(ts.split(".")[0], "%Y/%m/%d %H:%M:%S")), int(idx), float(util.split()[0])))
        except Exception:
            pass
    m = dict(marks)
    util = {}
    for sc in ("S1", "S2", "S3", "S4"):
        if sc in m and sc + "_end" in m:
            a, b = m[sc] - 1, m[sc + "_end"] + 1
            for g in (0, 1):
                xs = [u for t, i, u in rows if i == g and a <= t <= b]
                util[f"{sc}_gpu{g}"] = round(sum(xs) / len(xs), 1) if xs else None
    log(step="gpu_util", util=util)
    q = f"--quality {W}/quality.json" if os.path.exists(f"{W}/quality.json") else ""
    p = sh(f"cd {W} && python {TOOLS}/score.py --run {W}/run.json {q} --baseline {TOOLS}/{cfg.get('baseline', 'baseline.json')} > {W}/score.txt 2>&1; cat {W}/score.txt")
    if cfg.get("router"):
        try:
            log(step="router_stats", stats=json.loads(urllib.request.urlopen("http://localhost:8000/router/stats", timeout=5).read()))
        except Exception as e:
            log(step="router_stats", err=repr(e))
    sh(f"tar czf {W}/caches.tgz -C /root/.cache flashinfer vllm 2>&1 | tail -2; ls -la {W}/caches.tgz; du -sh /root/.cache/vllm /root/.cache/flashinfer")
    log(step="done")
    for pr in procs:
        pr.terminate()


if __name__ == "__main__":
    main()
