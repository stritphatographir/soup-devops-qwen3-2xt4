"""Run serve.py with several engine variants in one Kaggle session and benchmark each. Plan: <tools>/variants.json
[{"name":..., "serve_args": "--preset 8b --engine-args '...'", "env": {...}, "benches": ["bench args" | "lg:S1,S4" | "quality"]}]"""
import glob, json, os, subprocess, time, urllib.request
W = "/kaggle/working"
T = os.path.dirname(glob.glob("/kaggle/input/**/serve.py", recursive=True)[0])
T0 = time.time()
def log(**kw):
    kw["t"] = round(time.time() - T0, 1); print("LOG " + json.dumps(kw), flush=True)
    open(f"{W}/variants.jsonl", "a").write(json.dumps(kw) + "\n")
def sh(cmd, timeout=1800, env=None):
    t = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr, round(time.time() - t, 1)
    except subprocess.TimeoutExpired:
        return -9, "", "timeout", round(time.time() - t, 1)
def kill_matching(patterns):
    # Python scan of /proc: a `sh -c "pkill -f X"` would match (and kill) its own shell first.
    me = {os.getpid(), os.getppid()}
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if any(p in cmd for p in patterns):
            try:
                os.kill(int(pid), 9)
            except OSError:
                pass


def stop():
    # vLLM renames its workers (VLLM::Worker_TP0 ...): kill by name and by GPU ownership, then wait for free memory.
    kill_matching(["vllm serve", "router.py", "VLLM", "multiprocessing.spawn", "multiprocessing.resource_tracker"])
    gpu_pids = subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True,
                              capture_output=True, text=True).stdout.split()
    for p in gpu_pids:
        try:
            os.kill(int(p), 9)
        except (OSError, ValueError):
            pass
    out = []
    for _ in range(90):
        out = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                             capture_output=True, text=True).stdout.split()
        if out and all(int(x) < 600 for x in out):
            break
        time.sleep(2)
    log(step="stopped", gpu_mem=out)
PLAN = "variants_prof.json"
plan = json.load(open(os.environ.get("VARIANTS", f"{T}/{PLAN}")))
for v in plan:
    if time.time() - T0 > float(os.environ.get("BUDGET_S", 3 * 3600)):
        log(step="budget_stop"); break
    env = dict(os.environ, **v.get("env", {}))
    if v.get("pre"):
        rc, out, err, secs = sh(v["pre"]); log(step="pre", name=v["name"], rc=rc, secs=secs, tail=(out + err)[-600:])
    rc, out, err, secs = sh(f"python {T}/serve.py {v['serve_args']}", timeout=1500, env=env)
    os.system(f"cp {W}/engine.log {W}/engine_{v['name']}.log 2>/dev/null")
    log(step="start", name=v["name"], rc=rc, secs=secs, tail=(out + err)[-1500:] if rc else "")
    if rc:
        stop(); continue
    for b in v["benches"]:
        if b.startswith("lg:"):
            sc = b[3:]; f = f"{W}/lg_{v['name']}_{sc.replace(',', '')}.json"
            extra = " ".join(x for x in v.get("lg_args", "").split())
            rc, out, err, secs = sh(f"cd {W} && python {T}/loadgen.py --scenarios {sc} --out {f} {extra} && python {T}/score.py --run {f}")
            log(step="lg", name=v["name"], sc=sc, secs=secs, table=out[-1400:], err=err[-300:] if rc else "")
        elif b.startswith("prof:"):
            # prof:<seconds>:<bench args> — run a bench, profile the engine for <seconds> in the middle of it
            _, psecs, bargs = b.split(":", 2)
            bp = subprocess.Popen(f"python {T}/bench.py --url http://localhost:8000 --tag {v['name']}_prof {bargs}", shell=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(25)
            try:
                post = lambda path: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:8001/{path}", data=b"", method="POST"), timeout=900)
                post("start_profile"); time.sleep(float(psecs)); post("stop_profile")
                perr = ""
            except Exception as e:
                perr = repr(e)
            out = bp.communicate()[0]
            res = [json.loads(l[6:]) for l in out.splitlines() if l.startswith("BENCH ")]
            log(step="prof", name=v["name"], args=b, res=res[0] if res else None, err=perr)
            os.system(f"cd {W} && tar czf prof_{v['name']}_{len(os.listdir(W))}.tgz trace 2>/dev/null; rm -rf {W}/trace")
        elif b == "quality":
            rc, out, err, secs = sh(f"cd {W} && python {T}/quality.py --out {W}/quality_{v['name']}.json {v.get('q_args', '')}")
            log(step="quality", name=v["name"], res=[l for l in out.splitlines() if "quality_acc" in l])
        else:
            rc, out, err, secs = sh(f"python {T}/bench.py --url http://localhost:8000 --tag {v['name']} {b}")
            res = [json.loads(l[6:]) for l in out.splitlines() if l.startswith("BENCH ")]
            log(step="bench", name=v["name"], args=b, res=res[0] if res else None, err=err[-300:] if not res else "")
    stop()
log(step="done")
