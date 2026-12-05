"""One-command launcher: Qwen3-8B (or Qwen3-30B-A3B bonus) on Kaggle 2x T4.

    python serve.py                 # preset 8b  -> http://localhost:8000, model name qwen3-8b
    python serve.py --preset 30b    # bonus      -> model name qwen3-30b-a3b

Steps (timed, logged to /kaggle/working/serve_timing.json):
 1. install vLLM 0.34.0 from attached wheel files (falls back to PyPI)   } in parallel
 2. stage the prepared 8B target or download the pinned 30B target       }
 3. allow vLLM's FlashInfer backend on SM 7.5 and give the FlashInfer JIT a linkable libcuda
 4. restore FlashInfer JIT + torch.compile caches (optional, only speeds up start)
 5. start vLLM (TP2, FlashInfer attention, batch-dependent EAGLE3 on 8B) on :8001
 6. start the router (SJF queue + group admission of long prompts) on :8000
"""
import argparse, ctypes, glob, hashlib, json, os, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp"
MODELS = "/tmp/models"
PATTERNS = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja"]
PRESETS = {
    "8b": {"dataset": "tukhtakhunovamir/soup-qwen3-8b-mixed", "manifest": "8b-weight-sha256.json",
           "name": "qwen3-8b", "cache": "caches_8b.tgz", "humming_cache": "humming_cache_8b.tgz",
           "dir": "head-mixed-blocks-local", "base_dir": "mixed-blocks-local", "w8_lm_head": True,
            # Keep the graph set small enough to leave KV memory for up to 64 concurrent requests.
           "engine": "--linear-backend humming --max-num-seqs 64 --max-num-batched-tokens 4096 --compilation-config.max_cudagraph_capture_size 128"},
    "30b": {"repo": "Qwen/Qwen3-30B-A3B-GPTQ-Int4", "rev": "9b534e4318b7ebc3c961a839f13eb18b1833f441",
            "name": "qwen3-30b-a3b", "cache": "caches_30b.tgz", "dir": "q30",
            "spec": False}  # with speculation the MoE CUDA graphs leave only 0.28 GiB for KV cache,
}
# EAGLE3 head (Apache-2.0; derived from RedHatAI/Qwen3-8B-speculator.eagle3 @ 08610ffa by data-free
# symmetric W4 body / W8 lm_head g128 RTN repacking of its 9 linear weights via bench/quant_draft.py).
# The deployed Qwen3-8B target checks each proposal with its own weights.
HEAD = {
    "dataset": "tukhtakhunovamir/soup-draft-rtn4",
    "dir": "eagle3-w4",
    "sha256": {
        "config.json": "98fd1592802deebf5cb4d1070fd6364132b32d3196c9ce99fc711c1f6c78398e",
        "eagle3.py": "51a594450e6b67065e7902fbf50f550e294c9958703bead20d864f19612430b9",
        "model.safetensors": "f5e5926cb62874d7c26adb5a6e4c06bb0fbc1b4d073284f14141b3708a1f6e89",
        "quantize_config.json": "65fa642b2783fbfb259410100de9ab42243d042e17c97631d079da565f3db9e1",
    },
}
NGRAM = {"method": "ngram_gpu", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 4,
         "num_speculative_tokens_per_batch_size": [[1, 1, 4], [2, 4096, 0]]}
SPEC = {"model": f"{MODELS}/eagle3-w4", "num_speculative_tokens": 3,
        # Shorter draft schedule above batch 16 keeps T4 memory-bound in S1/S4 while preserving k=3 at batch 1-4.
        "num_speculative_tokens_per_batch_size": [[1, 4, 3], [5, 16, 2], [17, 4096, 1]],
        "use_local_argmax_reduction": True,
        "draft_tensor_parallel_size": 1,
        # the 1-layer draft head runs on Triton attention: it updates draft metadata in place (FlashInfer on SM75
        # rebuilds it on the CPU every draft step) and frees FlashInfer workspace for KV (var12: S3 9.2 -> 9.4)
        "attention_backend": "TRITON_ATTN"}
timing = {}
timing_lock = threading.Lock()
SPEC_KIND = "eagle3"


def mark(k):
    with timing_lock:
        timing[k] = round(time.time() - T0, 1)
        print(f"[serve +{timing[k]:7.1f}s] {k}", flush=True)
        path = f"{WORK}/serve_timing.json"
        with open(path + ".tmp", "w") as out:
            json.dump(timing, out)
        os.replace(path + ".tmp", path)


def run(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, **kw)


def find(name):
    local = glob.glob(os.path.join(HERE, name))
    return local[0] if local else next(glob.iglob(f"/kaggle/input/**/{name}", recursive=True), None)


def install():
    try:
        import vllm  # noqa: F401
        if vllm.__version__ == "0.34.0":
            return mark("vllm_already_installed")
    except Exception:
        pass
    ov, man = find("overlay.tar"), find("overlay_manifest.json")
    if ov and man:
        m = json.load(open(man))
        if m["python"].split()[0] == sys.version.split()[0]:
            # delete replaced packages first so no files of the image's old versions stay mixed in
            run("rm -rf " + " ".join(f"'{x}'" for x in m["removed"] + m["added"]))
            r = run(f"tar xf {ov} -C /")
            if r.returncode == 0:
                return mark("overlay_unpacked")
    whl = find("vllm-0.34.0-*.whl")
    if whl:
        r = run(f"pip install -q --no-index --find-links {os.path.dirname(whl)} vllm==0.34.0 aiohttp pyarrow")
        if r.returncode == 0:
            return mark("pip_offline_done")
    run("pip install -q vllm==0.34.0 aiohttp pyarrow", check=True)
    mark("pip_online_done")


def download(p, installed=None):
    import shutil
    target = Path(MODELS) / p["dir"]
    if "dataset" in p:
        from stage_weights import stage_checkpoint
        source = Path("/kaggle/input/datasets") / p["dataset"]
        if not (source / "config.json").is_file():
            source = Path("/kaggle/input") / Path(p["dataset"]).name
        checksums = json.loads((Path(HERE) / p["manifest"]).read_text())
        base_target = Path(MODELS) / p.get("base_dir", p["dir"])
        stage_checkpoint(source, base_target, checksums=checksums)
        mark("target_staged")
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(p["repo"], revision=p["rev"], local_dir=str(target),
                          allow_patterns=PATTERNS, max_workers=16)
    if p.get("spec", True) and SPEC_KIND == "eagle3":
        directory = Path(MODELS) / HEAD["dir"]
        checksums = HEAD.get("sha256", {})
        if "dataset" in HEAD:
            draft_src = Path("/kaggle/input/datasets") / HEAD["dataset"]
            if not (draft_src / "config.json").is_file():
                draft_src = Path("/kaggle/input") / Path(HEAD["dataset"]).name
            if not (draft_src / "config.json").is_file():
                raise FileNotFoundError(f"Missing attached draft dataset {HEAD['dataset']}")
            if not (directory / "model.safetensors").is_file():
                if directory.exists():
                    shutil.rmtree(directory)
                directory.mkdir(parents=True, exist_ok=True)
                for item in sorted(draft_src.iterdir()):
                    if item.is_file() and not item.name.startswith("."):
                        dst_file = directory / item.name
                        if item.name in checksums:
                            h = hashlib.sha256()
                            with item.open("rb") as sf, dst_file.open("wb") as df:
                                for chunk in iter(lambda: sf.read(8 * 1024 * 1024), b""):
                                    h.update(chunk)
                                    df.write(chunk)
                            if h.hexdigest() != checksums[item.name]:
                                raise ValueError(f"Unexpected SHA-256 for {item}")
                        else:
                            shutil.copy2(item, dst_file)
            for name in checksums:
                if not (directory / name).is_file():
                    raise FileNotFoundError(f"Missing draft file {directory / name}")
            mark("draft_w8_staged")
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(HEAD["repo"], revision=HEAD["rev"], local_dir=str(directory),
                              allow_patterns=list(checksums) or PATTERNS + ["*.py"], max_workers=8)
            for name, checksum in checksums.items():
                with (directory / name).open("rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != checksum:
                        raise ValueError(f"Unexpected SHA-256 for {directory / name}")
    if p.get("w8_lm_head"):
        if installed is not None:
            installed.wait()
        if not (target / "config.json").is_file():
            sys.path.insert(0, HERE)
            if not (Path(HERE) / "quant_lm_head.py").is_file():
                sys.path.insert(0, str(Path(HERE) / "bench"))
            import quant_lm_head
            quant_lm_head.prepare(base_target, target)
        mark("target_w8head_ready")
    mark("weights_done")


def patch_flashinfer_gate():
    # vLLM 0.34.0 raised FlashInfer's floor to SM80 over FlashInfer issue #3620 (prefill smem overrun on SM75),
    # which flashinfer 0.7.3 (the version vLLM pins) already fixes. Lower the floor back to SM75.
    import importlib.util
    f = os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin), "v1/attention/backends/flashinfer.py")
    s = open(f).read()
    s2 = s.replace("capability >= DeviceCapability(8, 0)", "capability >= DeviceCapability(7, 5)")
    if s2 != s:
        open(f, "w").write(s2)
    mark("flashinfer_gate_patched")


def patch_marlin_reduce():
    # Marlin splits K across thread blocks and sums the partial results in FP32 by default. FP16 partial sums
    # halve that traffic; outputs differ only by FP16 rounding (quality checked with the kit).
    import importlib.util
    f = os.path.join(os.path.dirname(importlib.util.find_spec("vllm").origin),
                     "model_executor/layers/quantization/utils/marlin_utils.py")
    s = open(f).read()
    s2 = s.replace("USE_FP32_REDUCE_DEFAULT = True", "USE_FP32_REDUCE_DEFAULT = False")
    if s2 != s:
        open(f, "w").write(s2)
    mark("marlin_fp16_reduce")


def link_libcuda():
    # FlashInfer JIT links with -lcuda; Kaggle only has /usr/local/nvidia/lib64/libcuda.so.<driver>.
    ctypes.CDLL("libcuda.so.1")
    path = next(os.path.realpath(l.split()[-1]) for l in open("/proc/self/maps") if "libcuda.so" in l)
    os.makedirs("/tmp/cudalink", exist_ok=True)
    if not os.path.exists("/tmp/cudalink/libcuda.so"):
        os.symlink(path, "/tmp/cudalink/libcuda.so")
    os.environ["LIBRARY_PATH"] = "/tmp/cudalink" + (":" + os.environ["LIBRARY_PATH"] if os.environ.get("LIBRARY_PATH") else "")
    mark("libcuda_linked")


def restore_cache(p):
    c = find(p["cache"])
    if c:
        os.makedirs("/root/.cache", exist_ok=True)
        run(f"tar xzf {c} -C /root/.cache")
        # FlashInfer's JIT path always runs ninja, and ninja rebuilds because the freshly installed sources are
        # newer than its log. Modules found in flashinfer/data/aot/<name>/<name>.so are loaded directly instead.
        import importlib.util
        aot = os.path.join(os.path.dirname(importlib.util.find_spec("flashinfer").origin), "data", "aot")
        for so in glob.glob("/root/.cache/flashinfer/*/75/cached_ops/*/*.so"):
            name = os.path.basename(os.path.dirname(so))
            if os.path.basename(so) == f"{name}.so":
                os.makedirs(os.path.join(aot, name), exist_ok=True)
                run(f"cp {so} {os.path.join(aot, name)}/")
    if p.get("humming_cache"):
        hc = find(p["humming_cache"])
        if hc:
            run(f"tar xzf {hc} -C {os.path.expanduser('~')}")
            mark("humming_cache_restored")
    mark("cache_restored" if c else "no_cache")


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=os.environ.get("PRESET", "8b"), choices=PRESETS)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--marlin-fp16-reduce", action="store_true", help="Marlin partial sums in FP16 (experiment)")
    ap.add_argument("--spec", default="eagle3", choices=("eagle3", "ngram"))
    ap.add_argument("--spec-json", default="", help="override the speculative config (experiments)")
    ap.add_argument("--engine-args", default="", help="extra vLLM args (experiments); later flags override")
    ap.add_argument("--router-args", default="", help="extra router args (experiments)")
    a = ap.parse_args()
    p = PRESETS[a.preset]
    global SPEC_KIND
    SPEC_KIND = None if a.no_spec else a.spec
    installed = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as downloads:
        weights = downloads.submit(download, p, installed)
        try:
            install()
        finally:
            installed.set()
        patch_flashinfer_gate()
        if a.marlin_fp16_reduce:
            patch_marlin_reduce()
        link_libcuda()
        restore_cache(p)
        weights.result()
    model = f"{MODELS}/{p['dir']}"
    cmd = (f"vllm serve {model} --served-model-name {p['name']} --dtype half --max-model-len 16384 "
           f"--attention-backend FLASHINFER --gpu-memory-utilization 0.94 --tensor-parallel-size 2 --port 8001 "
           # Keep the NCCL path used in the paired measurements. Run N used the custom path on a
           # different worker, so its speed alone cannot identify the faster collective.
           f"--disable-custom-all-reduce {p.get('engine', '')} {a.engine_args}")
    if not a.no_spec and p.get("spec", True):
        cmd += f" --speculative-config '{a.spec_json or json.dumps(SPEC if a.spec == 'eagle3' else NGRAM)}'"
    eng = subprocess.Popen(cmd, shell=True, start_new_session=True,
                           stdout=open(f"{WORK}/engine.log", "w"), stderr=subprocess.STDOUT)
    router = Path(HERE) / "router.py"
    if not router.is_file():
        router = Path(HERE) / "router" / "router.py"
    rt = subprocess.Popen(f"{sys.executable} {router} --port {a.port} --backends tp2=http://127.0.0.1:8001 "
                          # 'long' = >= 8000 NEW prompt characters (already-seen chat history is not counted)
                          f"--policy single --queue-order sjf --long-chars 8000 --prefix-cache-entries 4096 "
                          f"--long-prefills 8 --long-mode group {a.router_args}",
                          shell=True, start_new_session=True, stdout=open(f"{WORK}/router.log", "w"), stderr=subprocess.STDOUT)
    try:
        for port, event in ((8001, "engine_ready"), (a.port, "ready")):
            while not healthy(port):
                for proc, name in ((eng, "engine"), (rt, "router")):
                    if proc.poll() is not None:
                        with open(f"{WORK}/{name}.log") as log:
                            print(log.read()[-5000:])
                        sys.exit(f"{name} exited during startup")
                time.sleep(1)
            mark(event)
    except BaseException:
        for proc in (rt, eng):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise


if __name__ == "__main__":
    main()
