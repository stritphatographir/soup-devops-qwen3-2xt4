"""Private dual-T4 trial. Run from the repo or beside a flat tools bundle.

    python bench/replica_candidate.py --dry-run
    python bench/replica_candidate.py --port 8000
    python bench/replica_candidate.py --spec ngram --port 8000
    python bench/replica_candidate.py --model-dir /path/to/prepared/mixed-weights

The launcher stays in the foreground. Stop it to release both cards. Run the
unchanged kit/quality.py, kit/loadgen.py and kit/score.py against the router.
For a Kaggle kernel, pass --tools /path/to/attached/soup-tools.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time


TARGET = {
    'repo': 'Intel/Qwen3-8B-int4-AutoRound',
    'rev': 'f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1',
    'dir': 'intel-autoround-w4',
    'spec': False,  # serve.download should fetch only the target here.
}
DRAFT = 'AngelSlim/Qwen3-8B_eagle3'
DRAFT_REV = '9629dfce7a4a10564dd48d3e5485c3976095653c'
WORKSPACE_BYTES = 128 * 1024**2


def start(cmd, env, log_path, processes):
    print(shlex.join(map(str, cmd)), flush=True)
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    processes.append((proc, log_path))


def check_processes(processes):
    for proc, log_path in processes:
        if proc.poll() is not None:
            with log_path.open('rb') as log:
                log.seek(max(0, log_path.stat().st_size - 4000))
                tail = log.read().decode(errors='replace')
            raise RuntimeError(f'{log_path}: process exited with code {proc.returncode}\n{tail}')


def stop(processes):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc, _ in reversed(processes):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 10
        for proc, _ in processes:
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    ap.add_argument('--tools', type=Path, default=here if (here / 'serve.py').exists() else here.parent)
    ap.add_argument('--model-dir', type=Path, help='local Qwen3 mixed W4/W8 or W4 target')
    ap.add_argument('--spec', choices=('eagle3', 'ngram', 'none'), default='eagle3')
    ap.add_argument('--port', type=int, default=8000, help='router port, followed by two engine ports')
    ap.add_argument('--dry-run', action='store_true', help='print commands without setup or starting servers')
    args = ap.parse_args()
    if not 0 < args.port <= 65533:
        ap.error('choose a router port from 1 to 65533')
    tools_dir = args.tools.resolve()
    if not (tools_dir / 'serve.py').is_file():
        ap.error('pass --tools with the directory containing serve.py')
    router = tools_dir / 'router.py'
    if not router.is_file():
        router = tools_dir / 'router' / 'router.py'
    if not router.is_file():
        ap.error('cannot find router.py in the tools directory')
    sys.path.insert(0, str(tools_dir))
    import serve

    model_dir = args.model_dir.resolve() if args.model_dir else Path(serve.MODELS) / TARGET['dir']
    if args.model_dir and not (model_dir / 'config.json').is_file():
        ap.error(f'missing {model_dir / "config.json"}')
    draft_dir = Path(serve.MODELS) / 'angelslim-eagle3'
    spec = dict(serve.SPEC, method='eagle3', model=str(draft_dir), quantization=None)
    if args.spec == 'ngram':
        spec = serve.NGRAM
    base = ['vllm', 'serve', str(model_dir), '--served-model-name', 'qwen3-8b',
            '--host', '127.0.0.1', '--tensor-parallel-size', '1', '--dtype', 'half',
            '--attention-backend', 'FLASHINFER', '--linear-backend', 'marlin',
            '--max-model-len', '8192', '--gpu-memory-utilization', '0.94',
            '--max-num-seqs', '32', '--max-num-batched-tokens', '1024',
            '--compilation-config.max_cudagraph_capture_size', '64']
    if args.spec != 'none':
        base += ['--speculative-config', json.dumps(spec)]
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    if len(devices) != 2 or not all(devices) or devices[0] == devices[1]:
        ap.error('expose two distinct cards through CUDA_VISIBLE_DEVICES')
    ports = [args.port + 1, args.port + 2]
    endpoints = ','.join(f'g{i}=http://127.0.0.1:{p}' for i, p in enumerate(ports))
    proxy = [sys.executable, str(router), '--host', '127.0.0.1', '--port', str(args.port),
             '--backends', endpoints, '--policy', 'prefix', '--prefix-skew', '1',
             '--queue-order', 'sjf', '--long-chars', '8000', '--long-prefills', '3', '--long-mode', 'group']
    engines = [base + ['--port', str(port)] for port in ports]
    if args.dry_run:
        for device, cmd in zip(devices, engines):
            print(f'CUDA_VISIBLE_DEVICES={device} VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE={WORKSPACE_BYTES} {shlex.join(cmd)}')
        print(shlex.join(proxy))
        return

    for port in [args.port, *ports]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    serve.install()
    from importlib.metadata import version
    if version('vllm') != '0.34.0':
        raise RuntimeError('requires vLLM 0.34.0')
    serve.patch_flashinfer_gate()
    serve.link_libcuda()
    serve.restore_cache(serve.PRESETS['8b'])
    if not args.model_dir:
        serve.download(TARGET)
    if args.spec == 'eagle3':
        from huggingface_hub import snapshot_download
        snapshot_download(DRAFT, revision=DRAFT_REV, local_dir=str(draft_dir),
                          allow_patterns=['config.json', 'pytorch_model.bin'])

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    processes = []
    try:
        for rank, (device, port, command) in enumerate(zip(devices, ports, engines)):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device,
                       VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=str(WORKSPACE_BYTES))
            env.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
            start(command, env, Path(serve.WORK) / f'replica{rank}.log', processes)
            # Do the first cold JIT once. The second engine can reuse its disk cache.
            deadline = time.monotonic() + 900
            while not serve.healthy(port):
                check_processes(processes)
                if time.monotonic() > deadline:
                    raise TimeoutError(f'replica {rank} did not become healthy')
                time.sleep(1)
            serve.mark(f'replica{rank}_ready')
        start(proxy, os.environ, Path(serve.WORK) / 'router.log', processes)
        deadline = time.monotonic() + 30
        while not serve.healthy(args.port):
            check_processes(processes)
            if time.monotonic() > deadline:
                raise TimeoutError('router did not become healthy')
            time.sleep(0.25)
        serve.mark('ready')
        while True:
            check_processes(processes)
            time.sleep(1)
    finally:
        stop(processes)


if __name__ == '__main__':
    main()
