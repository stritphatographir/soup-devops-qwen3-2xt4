"""Private same-worker comparison on Kaggle. Run with the existing soup-tools inputs."""

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4


WORK = Path("/kaggle/working")
MODELS = {
    "autoround": ("Intel/Qwen3-8B-int4-AutoRound", "f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1"),
    "w8a8": ("nm-testing/Qwen3-8B-W8A8-INT8", "a3789cefd35d6d17869a4adc117975045b232f88"),
}
BASE_REV = "b968826d9c46dd6066d109eabc6255188de91218"

# Start the installed launcher in a fresh interpreter for each arm. Only the
# model, tokenizer or draft schedule named in the arm is changed.
LAUNCH = """
import json, os, sys
from pathlib import Path
tools, name, model, base_rev = sys.argv[1:]
sys.path.insert(0, tools)
import serve
target, *variants = name.split("+")
sys.argv = ["serve.py", "--preset", "30b" if name == "bonus" else "8b"]
if name in ("release", "release-humming", "bonus"):
    if name == "release-humming":
        sys.argv += ["--engine-args=--linear-backend humming"]
    serve.main()
    raise SystemExit(0)
# Freeze the December 4 control so rerunning this trial against a newer
# soup-tools dataset cannot silently change the reference weights or schedule.
serve.PRESETS["8b"] = dict(repo="JunHowie/Qwen3-8B-GPTQ-Int8",
                           rev="e131f54dea2ba1f99bbee218f75548ed00646cb9", name="qwen3-8b",
                           cache="caches_8b.tgz", dir="int8",
                           engine="--max-num-seqs 64 --compilation-config.max_cudagraph_capture_size 128")
serve.HEAD = dict(repo="RedHatAI/Qwen3-8B-speculator.eagle3",
                  rev="08610ffa01dd9f16731fe8f627b85905b6aa51c4", dir="eagle3")
serve.SPEC = dict(model=f"{serve.MODELS}/eagle3", num_speculative_tokens=3, attention_backend="TRITON_ATTN",
                  num_speculative_tokens_per_batch_size=[[1, 1, 3], [2, 4096, 0]])
sys.argv += ["--spec", "eagle3"]
if model != "null" or target == "head-autoround":
    from huggingface_hub import snapshot_download
    tok = "/tmp/models/original-tokenizer"
    snapshot_download("Qwen/Qwen3-8B", revision=base_rev, local_dir=tok,
                      allow_patterns=["*.json", "*.txt", "*.model", "*.jinja"])
    serve.PRESETS["8b"]["engine"] += " --tokenizer " + tok
if model != "null":
    repo, revision = json.loads(model)
    preset = serve.PRESETS["8b"]
    preset.update(repo=repo, rev=revision, dir=target)
if target == "draft-under-load" or "draft-under-load" in variants:
    serve.SPEC["num_speculative_tokens_per_batch_size"] = [[1, 4, 3], [5, 16, 2], [17, 4096, 1]]
if "draft-two-at-32" in variants:
    # 32 requests x 3 verification rows fits the existing 128-token graph limit.
    # Above 32, use at most 2 rows per request so a 64-request burst also fits.
    serve.SPEC["num_speculative_tokens_per_batch_size"] = [[1, 4, 3], [5, 32, 2], [33, 4096, 1]]
if "draft-three-at-32" in variants:
    serve.SPEC["num_speculative_tokens_per_batch_size"] = [[1, 32, 3], [33, 4096, 1]]
if target == "local-argmax" or "local-argmax" in variants:
    serve.SPEC["use_local_argmax_reduction"] = True
if target == "custom-collective" or "custom-collective" in variants:
    # vLLM uses BooleanOptionalAction. The last option restores stock dispatch.
    serve.PRESETS["8b"]["engine"] += " --no-disable-custom-all-reduce"
if "sharded-sampling" in variants:
    serve.PRESETS["8b"]["engine"] += " --enable-batch-sharded-sampling"
if target == "cache-only" or "cache-only" in variants:
    import subprocess
    plugin = "/tmp/soup-eagle-cache"
    subprocess.run([sys.executable, "/tmp/eagle_cache_only.py", "install", plugin], check=True)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [plugin, os.environ.get("PYTHONPATH")]))
    os.environ["SOUP_EAGLE_CACHE"] = "fast"
if "ngram" in variants:
    sys.argv += ["--spec", "ngram"]
mounted = target in ("mixed-gates", "mixed-blocks", "head-mixed-blocks", "head-autoround")
sharegpt = "sharegpt" in variants
if sharegpt:
    serve.HEAD = dict(repo="Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh",
                      rev="8a22ef407556c79e4ff5684d3001c1f9bd189e05", dir="eagle3-sharegpt")
    serve.SPEC.update(method="eagle3", model=f"{serve.MODELS}/{serve.HEAD['dir']}",
                      draft_load_config={"load_format": "hf"})
if mounted:
    # The dataset contains the same mixed-blocks export as the CPU preparation notebook.
    dataset = Path("/kaggle/input/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed")
    if target == "mixed-blocks" and dataset.is_dir():
        import hashlib
        expected = "fcbf8f3d8d77335c022de3a5bde06e25a7bdbddd42336a575abbe81a2912a6a6"
        if hashlib.sha256((dataset / "config.json").read_bytes()).hexdigest() != expected:
            raise RuntimeError("Unexpected mixed-blocks dataset version")
        source = dataset
    else:
        config, = Path("/kaggle/input").glob("**/" + target + "/config.json")
        source = config.parent
    serve.PRESETS["8b"]["dir"] = target + ("-local" if "staged" in variants else "")
if mounted or sharegpt:
    def download_trial(preset):
        from huggingface_hub import snapshot_download
        weights = Path(serve.MODELS) / preset["dir"]
        if mounted:
            if "staged" in variants:
                from stage_weights import stage_checkpoint
                manifest = source / "weights-sha256.json"
                checksums = json.loads(manifest.read_text()) if manifest.is_file() else None
                stage_checkpoint(source, weights, checksums=checksums)
                serve.mark("target_staged")
            else:
                weights.parent.mkdir(exist_ok=True, parents=True)
                if not weights.exists():
                    weights.symlink_to(source, target_is_directory=True)
                if weights.resolve() != source.resolve():
                    raise RuntimeError(f"Wrong checkpoint at {weights}")
        else:
            snapshot_download(preset["repo"], revision=preset["rev"], local_dir=str(weights),
                              allow_patterns=serve.PATTERNS, max_workers=16)
        if serve.SPEC_KIND == "eagle3":
            head = serve.HEAD
            head_dir = Path(serve.MODELS) / head["dir"]
            patterns = ["config.json", "pytorch_model.bin"] if sharegpt else serve.PATTERNS + ["*.py"]
            snapshot_download(head["repo"], revision=head["rev"], local_dir=str(head_dir),
                              allow_patterns=patterns, max_workers=8)
            if sharegpt:
                import hashlib
                checksums = {
                    "config.json": "360aa6861f74205c9b07dede8325b4638464d077c895f438e4ee20f0b2512dd7",
                    "pytorch_model.bin": "04e6b4eadcde9a441d325c50c547ed027fe6d8da49ec758a7180d8c176732a19",
                }
                for filename, expected in checksums.items():
                    with (head_dir / filename).open("rb") as src:
                        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                            raise ValueError(f"Wrong ShareGPT draft file: {filename}")
        serve.mark("weights_done")
    serve.download = download_trial
serve.main()
"""


def command(args, *, env=None, timeout=1800):
    print("Running", " ".join(str(v) for v in args[:2]), flush=True)
    subprocess.run(args, cwd=WORK, env=env, check=True, timeout=timeout)


def run_load(tools, model_name, seed, output):
    args = [sys.executable, tools / "loadgen.py", "--model", model_name,
            "--seed", str(seed), "--out", output / "run.json"]
    # Mark the kit's own boundaries. S2 can finish long before its 600 s denominator.
    marks = {}
    with subprocess.Popen(["timeout", "1800", *args], cwd=WORK, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as load:
        for line in load.stdout:
            print(line, end="", flush=True)
            if line.startswith("== S"):
                marks[line.split()[1].strip(":")] = [time.time()]
            elif line.startswith("   S"):
                marks[line.split()[0].strip(":")].append(time.time())
        if load.wait():
            raise subprocess.CalledProcessError(load.returncode, args)
    (output / "scenario_times.json").write_text(json.dumps(marks))


def stop_arm(marker):
    # A successful serve.py exits after spawning two new process groups. The
    # random environment marker identifies only descendants of this arm.
    import psutil

    children = []
    for proc in psutil.process_iter():
        try:
            if proc.environ().get("SOUP_TRIAL_ARM") == marker:
                children.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for proc in children:
        try:
            proc.send_signal(signal.SIGTERM)
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children, timeout=12)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    for _ in range(30):
        memory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).split()
        if len(memory) == 2 and all(int(m) < 600 for m in memory):
            return
        time.sleep(2)
    raise RuntimeError(f"GPU memory was still in use after {marker}: {memory}")


def start_baseline(tools, name, env, output):
    # Run the organiser's file unchanged. Run this arm first on a clean worker:
    # candidate launchers modify vLLM's attention backend selection.
    command([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import serve; serve.install()",
             str(tools)], env=env)
    script_name = "serve_baseline.sh" if name == "baseline" else "serve_baseline_30b.sh"
    script = next(path for path in (tools / script_name, Path("/tmp") / script_name) if path.is_file())
    with (output / "baseline-engine.log").open("w") as server_log:
        process = subprocess.Popen(["bash", script], cwd=WORK, stdout=server_log,
                                   stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 1200
        while process.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen("http://localhost:8000/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                pass
            time.sleep(2)
    tail = (output / "baseline-engine.log").read_text(errors="replace")[-3000:]
    raise RuntimeError(f"Official baseline startup failed. {tail}")


def confirm_linear_backend(log, output, expected):
    selected = re.compile(r"\(Worker_TP([01]) pid=\d+\).*?\bUsing (\w+LinearKernel) for "
                          r"(?:AutoGPTQLinearMethod|CompressedTensorsWNA16)\b")
    evidence = {"0": {}, "1": {}}
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            if match := selected.search(line):
                rank, kernel = match.groups()
                evidence[rank][kernel] = line
    (output / "linear-backend.json").write_text(json.dumps({"expected": expected, "ranks": evidence}, indent=2))
    if any(set(kernels) != {expected} for kernels in evidence.values()):
        raise RuntimeError(f"Expected {expected} on both tensor-parallel ranks. See {output}/linear-backend.json")


def run_arm(tools, name, seed, hidden_seeds=(), *, expected_kernel=None, after_load=None):
    output = WORK / name
    output.mkdir(exist_ok=True)
    marker = uuid4().hex
    env = dict(os.environ, SOUP_TRIAL_ARM=marker)
    if "staged" in name.split("+"):
        helper_dir = Path(globals().get("__file__", WORK / "trial.py")).resolve().parent
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [
            str(helper_dir), str(helper_dir.parent), env.get("PYTHONPATH")
        ]))
    print(f"Starting arm {name} (seed {seed})", flush=True)
    try:
        bonus = name in ("bonus", "bonus-baseline")
        if name in ("baseline", "bonus-baseline"):
            start = time.monotonic()
            start_baseline(tools, name, env, output)
            elapsed = time.monotonic() - start
            print(f"{name} ready in {elapsed:.1f} s", flush=True)
            (output / "baseline_timing.json").write_text(json.dumps({"ready": elapsed}))
        else:
            target = name.split("+", 1)[0]
            command([sys.executable, "-c", LAUNCH, str(tools), name, json.dumps(MODELS.get(target)), BASE_REV],
                    env=env, timeout=1200)
            timing = json.loads((WORK / "serve_timing.json").read_text())
            print(f"{name} ready in {timing['ready']:.1f} s", flush=True)
            if name == "release-humming":
                expected_kernel = "HummingLinearKernel"
            if expected_kernel is not None:
                confirm_linear_backend(WORK / "engine.log", output, expected_kernel)
        model_name = "qwen3-30b-a3b" if bonus else "qwen3-8b"
        quality = [sys.executable, tools / "quality.py", "--model", model_name]
        command([*quality, "--out", output / "quality.json"])
        for quality_seed in hidden_seeds:
            command([*quality, "--out", output / f"quality-{quality_seed}.json",
                     "--split", "hidden", "--seed", str(quality_seed)])
        with (output / "gpu.csv").open("w") as samples:
            gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                    "--format=csv,noheader", "-l", "1"], stdout=samples)
            try:
                run_load(tools, model_name, seed, output)
            finally:
                gpu.terminate()
                gpu.wait()
        base = tools / ("baseline_30b.json" if bonus else "baseline.json")
        score_args = [sys.executable, tools / "score.py", "--run", output / "run.json",
                      "--quality", output / "quality.json", "--baseline", base]
        score = subprocess.check_output(score_args, text=True)
        (output / "score.txt").write_text(score)
        print(name, score, flush=True)
        paired = WORK / ("bonus-baseline" if bonus else "baseline")
        if output != paired and (paired / "run.json").exists():
            score_args[-1] = paired / "run.json"
            if hidden_seeds:
                score_args[5] = output / f"quality-{hidden_seeds[0]}.json"
                base_quality = paired / f"quality-{hidden_seeds[0]}.json"
            else:
                base_quality = paired / "quality.json"
            paired_score = subprocess.check_output([*score_args, "--baseline-quality", base_quality], text=True)
            (output / "paired-score.txt").write_text(paired_score)
            print(name, "same-worker baseline", paired_score, flush=True)
        if after_load is not None:
            after_load(name, model_name, output)
    finally:
        try:
            stop_arm(marker)
        finally:
            for filename in ("serve_timing.json", "engine.log", "router.log"):
                path = WORK / filename
                if path.exists():
                    shutil.move(str(path), output / filename)


def main(arms, seed=1, hidden_seeds=(), quality_seeds_by_arm=None, *, after_load=None):
    tools = next(path.parent for path in Path("/kaggle/input").rglob("serve.py")
                 if (path.parent / "contest.json").is_file())
    if any(name in arms[1:] for name in ("baseline", "bonus-baseline")):
        raise ValueError("Run the stock baseline first on a clean worker")
    supported = set(MODELS) | {"control", "release", "release-humming", "baseline", "bonus", "bonus-baseline", "draft-under-load",
                               "mixed-gates", "mixed-blocks", "head-autoround", "head-mixed-blocks",
                               "cache-only", "local-argmax", "custom-collective"}
    for name in arms:
        target, *variants = name.split("+")
        if target not in supported or (target == "release-humming" and variants) or set(variants) - {
            "ngram", "local-argmax", "draft-under-load", "draft-two-at-32", "cache-only", "custom-collective",
            "staged", "sharegpt", "draft-three-at-32", "sharded-sampling",
        }:
            raise ValueError(f"Unknown candidate {name}")
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    if len(gpus.splitlines()) != 2 or not all("T4" in name for name in gpus.splitlines()):
        raise RuntimeError(f"Expected two T4 GPUs, got {gpus!r}")
    topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    (WORK / "topology.txt").write_text(topology)
    print(topology, flush=True)
    completed = []
    failures = {}
    skipped = []
    for arm in arms:
        try:
            if "custom-collective" in arm.split("+"):
                peers = subprocess.check_output([
                    sys.executable, "-c", "import torch; print(int(torch.cuda.can_device_access_peer(0, 1) "
                    "and torch.cuda.can_device_access_peer(1, 0)))"], text=True).strip()
                if peers != "1":
                    print("Stock collective would fall back to NCCL on this pair. Skipping duplicate arm.", flush=True)
                    skipped.append(arm)
                    continue
            quality_seeds = (quality_seeds_by_arm or {}).get(arm, hidden_seeds)
            expected_kernel = "MarlinLinearKernel" if arm == "release" and "release-humming" in arms else None
            run_arm(tools, arm, seed, quality_seeds, expected_kernel=expected_kernel, after_load=after_load)
            completed.append(arm)
        except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
            print(f"{arm} failed: {exc}", flush=True)
            failures[arm] = str(exc)
            if arm in ("baseline", "bonus-baseline"):
                raise
        finally:
            status = {"completed": completed, "failed": failures, "skipped": skipped}
            (WORK / "trial_status.json").write_text(json.dumps(status, indent=2))
    if not any(arm not in ("baseline", "bonus-baseline") for arm in completed) and failures:
        raise RuntimeError(f"No candidate completed: {list(failures)}")
    if failures:
        print("Saving completed comparisons. Failed arms:", list(failures), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["autoround", "control"])
