"""Test a fixed Qwen3-8B W8A8 target on the 2 x T4 launcher.

    python kernel_candidate.py serve --launcher /path/to/serve.py
    python kernel_candidate.py serve --launcher /path/to/serve.py --dp4a
    python kernel_candidate.py check  # installed vLLM 0.34.0 and one T4

The optional kernel uses the same signed INT8 operands, INT32 accumulator and
scale order as CUTLASS. It handles at most four token rows. CUTLASS handles
larger shapes. The launcher checks the custom kernel against CUTLASS before
starting the server. Its plugin and compile cache are private to that run.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

try:
    import triton
    import triton.language as tl
except ImportError:
    # The launcher can install the serving environment after this module starts.
    pass
else:
    @triton.jit
    def _gemv(A, W, SA, SW, Y, M: tl.constexpr, N: tl.constexpr, K4: tl.constexpr,
              BLOCK_N: tl.constexpr, BLOCK_K4: tl.constexpr):
        cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        packs = tl.arange(0, BLOCK_K4)
        # W is contiguous in K. Each word holds four signed INT8 values.
        weights = tl.load(W + cols[:, None] * K4 + packs[None, :],
                          mask=packs[None, :] < K4, other=0)
        weight_scale = tl.load(SW + cols)
        for row in tl.static_range(M):
            activations = tl.load(A + row * K4 + packs, mask=packs < K4, other=0)
            partial = tl.inline_asm_elementwise(
                asm="dp4a.s32.s32 $0, $1, $2, 0;",
                constraints="=r,r,r",
                args=[weights, activations[None, :]], dtype=tl.int32,
                is_pure=True, pack=1,
            )
            sums = tl.sum(partial, axis=1)
            value = (sums.to(tl.float32) * weight_scale) * tl.load(SA + row)
            tl.store(Y + row * N + cols, value)

REPO = "nm-testing/Qwen3-8B-W8A8-INT8"
REVISION = "a3789cefd35d6d17869a4adc117975045b232f88"
# TP2 fused QKV, attention output, gate-up, and MLP output.
SHAPES = ((4096, 3072), (2048, 4096), (4096, 12288), (6144, 4096))


def gemv(a, b, sa, sb):
    import torch
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    k4 = k // 4
    _gemv[(n // 8,)](
        a.view(torch.int32), b.T.view(torch.int32), sa, sb, out, m, n, k4,
        8, triton.next_power_of_2(k4), num_warps=8, enable_fp_fusion=False,
    )
    return out


def register():
    """vLLM general plugin entry point, called in each worker."""
    import torch
    from vllm import _custom_ops as ops

    original = ops.cutlass_scaled_mm

    @torch.library.custom_op("soup_t4::w8a8", mutates_args=(), device_types="cuda")
    def scaled(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor,
               sb: torch.Tensor) -> torch.Tensor:
        m, k = a.shape
        n = b.shape[1]
        if (1 <= m <= 4 and (k, n) in SHAPES and a.is_contiguous()
                and b.T.is_contiguous() and sa.numel() == m and sb.numel() == n
                and sa.is_contiguous() and sb.is_contiguous()):
            return gemv(a, b, sa, sb)
        return original(a, b, sa, sb, torch.float16)

    @scaled.register_fake
    def fake(a, b, sa, sb):
        return a.new_empty((a.shape[0], b.shape[1]), dtype=torch.float16)

    def dispatch(a, b, scale_a, scale_b, out_dtype, bias=None):
        if (bias is None and out_dtype == torch.float16 and a.ndim == 2
                and a.dtype == torch.int8 and b.dtype == torch.int8
                and scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32):
            return scaled(a, b, scale_a, scale_b)
        return original(a, b, scale_a, scale_b, out_dtype, bias)

    ops.cutlass_scaled_mm = dispatch


def check():
    import torch
    import vllm
    from vllm import _custom_ops as ops

    if vllm.__version__ != "0.34.0" or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("check requires vLLM 0.34.0 on SM75")
    reference = ops.cutlass_scaled_mm
    register()
    torch.manual_seed(197)
    for k, n in SHAPES:
        b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda").T
        sb = torch.rand((n, 1), device="cuda") / 64
        for m in (1, 2, 3, 4):
            a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
            sa = torch.rand((m, 1), device="cuda") / 64

            def cutlass():
                return reference(a, b, sa, sb, torch.float16)

            def candidate():
                return ops.cutlass_scaled_mm(a, b, sa, sb, torch.float16)

            expected = cutlass()
            torch.testing.assert_close(gemv(a, b, sa, sb), expected, rtol=0, atol=0)
            torch.testing.assert_close(candidate(), expected, rtol=0, atol=0)
            times = {}
            for name, fn in (("cutlass", cutlass), ("dp4a", candidate)):
                # Graph replay excludes Python overhead. Each weight exceeds T4 L2.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = fn()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                samples = []
                for _ in range(5):
                    start.record()
                    for _ in range(20):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / 20)
                times[name + "_us"] = round(statistics.median(samples), 1)
                del output, graph
            print(json.dumps(dict(m=m, k=k, n=n, matches=True, **times)), flush=True)


def serve(args):
    launcher_path = args.launcher.resolve()
    spec = importlib.util.spec_from_file_location("soup_serve", launcher_path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.PRESETS["8b"].update(repo=REPO, rev=REVISION, dir="w8a8-cutlass")
    if args.dp4a:
        root = Path(tempfile.mkdtemp(prefix="soup-t4-dp4a-"))
        plugin = root / "soup_t4_w8a8-1.dist-info"
        plugin.mkdir()
        (plugin / "METADATA").write_text("Metadata-Version: 2.1\nName: soup-t4-w8a8\nVersion: 1\n")
        (plugin / "entry_points.txt").write_text(
            "[vllm.general_plugins]\nsoup_t4_w8a8 = kernel_candidate:register\n"
        )
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(root), str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
        )
        if "VLLM_PLUGINS" in os.environ:
            plugins = os.environ["VLLM_PLUGINS"].split(",")
            os.environ["VLLM_PLUGINS"] = ",".join(filter(None, [*plugins, "soup_t4_w8a8"]))
        os.environ["VLLM_CACHE_ROOT"] = str(root / "vllm-cache")
        install = launcher.install

        def install_and_check():
            install()
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "check"],
                env={**os.environ, "VLLM_PLUGINS": ""}, check=True,
            )

        launcher.install = install_and_check
    sys.argv = [str(launcher_path), "--preset", "8b"]
    launcher.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check")
    start = modes.add_parser("serve")
    start.add_argument("--launcher", required=True, type=Path)
    start.add_argument("--dp4a", action="store_true")
    args = parser.parse_args()
    if args.mode == "check":
        check()
    else:
        serve(args)


if __name__ == "__main__":
    main()
