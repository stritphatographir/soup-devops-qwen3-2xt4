# Qwen3-8B prefill on Tesla T4

**Try the patched FlashInfer backend first.** FlashInfer 0.7.3 ships an FP16 paged prefill kernel that uses Turing tensor cores. It accepts this model’s head size and GQA ratio. It reads the existing KV pages directly. The vLLM 0.34.0 gate still cites an upstream bug that FlashInfer closed. Confidence is high in the source finding. The exact Kaggle build, numerical result, and TP2 speed still need a T4 run. [vLLM gate and issue references](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L692-L706) · [Upstream issue and maintainer’s conclusion](https://github.com/flashinfer-ai/flashinfer/issues/3620)

## What the Kaggle run established

The first T4 run found a **linker failure**. It had torch 2.14.0, FlashInfer 0.7.3, and nvcc 13.0.88. The single-prefill JIT reached the link step and failed with `cannot find -lcuda`. Both vLLM backend runs then stopped while linking the separate FlashInfer sampling module. The logs show no end-to-end throughput result. Dense, forced efficient SDPA succeeded at **5.32 ms for 2,048 tokens** and **13.24 ms for 3,500 tokens**, with 32 Q heads and already-replicated K/V. Confidence is high for those two timings and the link diagnosis. [Kaggle toolkit and single-layer results](/home/homelab/.t3/projects/soup-devops-task/results/attn1/attn.jsonl:2) · [vLLM failures](/home/homelab/.t3/projects/soup-devops-task/results/attn1/attn.jsonl:7)

A low-cost retry gives the linker an unversioned name for the real driver library that the running GPU process can load. Run the following once in the shell that launches the probes and workers. The directory is private to this run. No toolkit reinstall or system-directory write is needed. The link test also calls `cuInit(0)` through the resulting executable. This repair has not been run in the Kaggle container here. [FlashInfer linker flags](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/cpp_ext.py#L273-L289)

```sh
set -e
driver_path=$(python - <<'PYDRIVER'
import ctypes
from pathlib import Path
ctypes.CDLL("libcuda.so.1")
for line in Path("/proc/self/maps").read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and Path(fields[5]).name.startswith("libcuda.so"):
        print(Path(fields[5]).resolve(strict=True))
        break
else:
    raise SystemExit("Could not locate the loaded NVIDIA driver library")
PYDRIVER
)
link_dir=$(mktemp -d)
ln -s "$driver_path" "$link_dir/libcuda.so"
export LIBRARY_PATH="$link_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
c++ -x c++ - -lcuda -o "$link_dir/check" <<'CPP'
extern "C" int cuInit(unsigned int);
int main() { return cuInit(0); }
CPP
"$link_dir/check"
```

For an attention-only comparison, apply `VLLM_USE_FLASHINFER_SAMPLER=0` to **both** engine commands. This also lets the SDPA plugin or stock Triton run independently of the sampling JIT. FlashInfer paged attention still needs its own module to link. [vLLM sampler switch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/sample/ops/topk_topp_sampler.py#L73-L93)

## What the compiler emits

**Confirmed for Triton 3.8.0.** The regular dot-to-MMA rewrite exits at compute capability below 80. The SM75 checks elsewhere in the file describe an MMA encoding that this rewrite never reaches on T4. Both Q × K and P × V in vLLM use ordinary `tl.dot`. The vLLM wheel pins torch 2.14.0 and flashinfer-python 0.7.3. Linux torch 2.14.0 declares `triton~=3.8.0`. [Triton rewrite, lines 499–509](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L499-L509) · [vLLM dot operations, lines 654–714](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L654-L714) · [torch release metadata](https://pypi.org/pypi/torch/2.14.0/json)

I compiled the wheel’s unmodified `kernel_unified_attention` and its JIT helpers offline with Triton 3.8.0. The host launcher received shape and stride stand-ins. The compiler target was explicit. The case used one 2,048-token causal request, FP16 Q/K/V, 16 local Q heads, 4 local KV heads, head size 128, page size 16, and the default 2D launch. I disassembled both cubins with Triton’s bundled `cuobjdump -sass`. Counts below are static instruction sites. The offline compile supplies no runtime or utilization measurement. [Compile harness](/home/homelab/.cache/t4-src.eON11D/compile_kernel.py) · [SM75 disassembly](/home/homelab/.cache/t4-src.eON11D/sm75.sass) · [SM80 disassembly](/home/homelab/.cache/t4-src.eON11D/sm80.sass)

| Target | Launch grid | Warps | Stages | SASS FFMA | SASS HMMA |
|---|---|---:|---:|---:|---:|
| SM75 | 513 × 4 | 4 | 3 | 1,030 | 0 |
| SM80 control | 513 × 4 | 4 | 3 | 6 | 16 |

The saved profile reports **25.541 ms per call across 1,836 calls**, 63.07% self CUDA time for unified attention, and 34.52% for the Marlin operator. Its harness runs on one card, leaves TP at the default, disables prefix caching, and profiles both a prefill pass and a mixed pass. The log retains the tail of stdout. The average includes different step shapes. It cannot establish the latency for one fixed 2,048-token TP2 chunk. To verify the production specialization, set `TRITON_CACHE_DIR` to a fresh directory before launch and disassemble the resulting `kernel_unified_attention.cubin` files. [Saved profile](/home/homelab/.t3/projects/soup-devops-task/results/prof2/prof.jsonl:4) · [Profile harness](/home/homelab/.t3/projects/soup-devops-task/results/prof2/prefill.py:5)

## What vLLM can tune

- TP2 gives 16 Q heads and 4 KV heads per card. Four Q heads share each KV head. The generic launcher picks `BLOCK_M=16`, hence `BLOCK_Q=4` query tokens, and `TILE_SIZE_PREFILL=32` KV tokens. This gives little KV reuse across query tokens. The special large-head and AMD tuning branches do not cover this shape on T4. A source-only experiment could try `BLOCK_M=32/64` and KV tiles of 32/64 on long queries. Measure spills, runtime, and output error. No T4 tile benchmark here establishes an optimum. Larger tiles still go through the same compiler rewrite. [Tile sizes](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L924-L939) · [Query blocks and launch parameters](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L1065-L1130)
- The 3D kernel splits KV across softmax segments. The usual TP2 request threshold is 128 / 4 = 32, with 16 segments. Decode graph capture can round the threshold to a capture size. A query longer than 8 tokens forces 2D. Small batches also need enough scratch rows. For a long prefill, changing the decode threshold alone has no effect. In 2D, the launcher uses the prefill tile even for a decode-shaped batch. [Builder settings](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L130-L151) · [Query limit](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L30-L38) · [Dispatch conditions](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L1213-L1242) · [Launch grids](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L1381-L1395)
- I found no vLLM environment variable for these CUDA tile sizes, warps, stages, or a forced long-query split-KV. `VLLM_BATCH_INVARIANT` can force 2D. `VLLM_TRITON_USE_TD` selects tensor descriptors and defaults off on CUDA. The cache page size is a separate setting. None of these enables SM75 MMA. Confidence is high for this wheel. [Batch-invariant gate](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_unified_attention.py#L1221-L1242) · [Tensor-descriptor setting](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L566-L580)
- Triton’s separate `context_attention_fwd` is used here for bidirectional encoder attention. The legacy `chunked_prefill_paged_decode` calls a different prefix-prefill function. Both use `tl.dot`. `merge_attn_states` consumes already-computed outputs and log-sum-exp values. The bundled CUDA `FLASH_ATTN` backend requires SM80. The `TRITON_FLASHINFER` composite targets different head sizes and SM100. The HPC backend requires SM90. I found no stock selectable CUTLASS paged-prefill backend for this T4 case. [Encoder dispatch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L755-L802) · [Encoder dot](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/triton_prefill_attention.py#L232-L262) · [Legacy dispatch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/chunked_prefill_paged_decode.py#L297-L353) · [Prefix dot](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/prefix_prefill.py#L307-L360) · [Merge](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/ops/merge_attn_states.py#L71-L99) · [FlashAttention](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flash_attn.py#L457-L459) · [Composite](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_flashinfer.py#L13-L24) · [HPC gate](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/hpc_attn.py#L307-L313)

## Run FlashInfer paged prefill

1. Use `flashinfer-python==0.7.3`, FP16 activations and KV cache, and a supported native page size of 16, 32, or 64. In the disposable vLLM 0.34.0 install, lower only the floor in `FlashInferBackend.supports_compute_capability` from `DeviceCapability(8, 0)` to `DeviceCapability(7, 5)`. Select `--attention-backend FLASHINFER` explicitly. Restart the engine so both TP workers load the change. The ordinary native wrapper chooses FlashInfer’s FA2 implementation on T4. The head-dimension JIT restriction for newer architectures starts above 256. FP16 QK and PV use Turing’s `mma.sync.aligned.m16n8k8` instructions. [vLLM page sizes](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L586-L606) · [FA2 selection](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/utils.py#L608-L663) · [Head size gate](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/attention/modules.py#L1631-L1664) · [QK](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/include/flashinfer/attention/prefill.cuh#L1704-L1717) · [PV](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/include/flashinfer/attention/prefill.cuh#L2281-L2290) · [Turing MMA](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/include/flashinfer/mma.cuh#L397-L433)
2. Check the actual toolkit in the worker environment. A cold JIT needs a compatible CUDA toolkit with `nvcc` that lists `sm_75`, a C++17 host compiler, Ninja, CUDA headers, linkable `libcudart` and `libcuda` (a link-time driver stub is sufficient), Python development headers, and the FlashInfer and TVM-FFI headers. The wheel supplies the FlashInfer source and bundled includes. The driver must support the generated binary at run time. A compatible precompiled JIT module can avoid compilation. An installed CUDA runtime wheel or a CUDA version in `nvidia-smi` alone does not supply this toolchain. FlashInfer uses `CUDA_HOME` or `CUDA_PATH`, then looks for `nvcc`. It supports `FLASHINFER_NVCC` and `CXX`. Use a writable `FLASHINFER_WORKSPACE_BASE` and include cold compile time separately. [Build includes](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/cpp_ext.py#L136-L177) · [Compiler and linker](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/cpp_ext.py#L263-L289) · [Architecture selection](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/compilation_context.py#L112-L130) · [JIT cache/build](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/core.py#L574-L640)
3. The old failure was a launch-time shared-memory overrun on a T4 with FP16 and head size 128. Upstream closed issue 3620 against merged PR 3526. PR 3621, quoted in the vLLM comment, was superseded. The 0.7.3 wheel contains the zero-size optional storage fix and clamps the paged launcher to the opt-in shared-memory limit. A successful import or a successful contiguous `single_prefill_with_kv_cache` call does not exercise this launcher. Test a paged, partial-last-page case before timing. [Merged fix](https://github.com/flashinfer-ai/flashinfer/pull/3526) · [Superseded PR](https://github.com/flashinfer-ai/flashinfer/pull/3621) · [Released storage](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/include/flashinfer/attention/prefill.cuh#L140-L238) · [Released paged launcher](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/include/flashinfer/attention/prefill.cuh#L5298-L5335)

Run these checks inside the Kaggle environment. The optional architecture override is `FLASHINFER_CUDA_ARCH_LIST=7.5`. Auto-detection also works with two visible T4s.

```sh
command -v nvcc c++ ninja
nvcc --version
nvcc --list-gpu-code | grep sm_75
python -c 'import torch,triton,flashinfer; print(torch.__version__, torch.version.cuda, triton.__version__, flashinfer.__version__, torch.cuda.get_device_capability())'
```

This small check uses the same FP16 interleaved K/V layout as the vLLM native path. It reads physical page 2 followed by page 0. With 5 queries and 21 keys, query zero must see keys 0 through 16. The small FP32 reference uses an explicit mask independent of FlashInfer. The tolerance is a proposed smoke-test threshold. [Paged wrapper API and causal example](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/prefill.py#L2839-L2893)

```python
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper

torch.manual_seed(1)
dev = "cuda"
i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=dev)
q = torch.randn(5, 16, 128, device=dev, dtype=torch.float16)
packed = torch.randn(3, 16, 4, 256, device=dev, dtype=torch.float16)
k, v = packed.chunk(2, dim=-1)
pages = i32([2, 0])
workspace = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
op = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
op.plan(i32([0, 5]), i32([0, 2]), pages, i32([5]), 16, 4, 128, 16,
        causal=True, q_data_type=q.dtype, kv_data_type=k.dtype)
out = op.run(q, (k, v))
kd, vd = packed.index_select(0, pages).flatten(0, 1)[:21].chunk(2, dim=-1)
kd, vd = [x.float().repeat_interleave(4, dim=1) for x in (kd, vd)]
s = torch.einsum("qhd,khd->hqk", q.float(), kd) * 128**-0.5
keep = torch.arange(21, device=dev) <= 16 + torch.arange(5, device=dev)[:, None]
ref = torch.einsum("hqk,khd->qhd", s.masked_fill(~keep, -torch.inf).softmax(-1), vd)
torch.testing.assert_close(out.float(), ref, atol=3e-3, rtol=3e-3)
```

Then test a 2,048-token prefill and a later chunk with a real prefix. FlashInfer’s native backend splits its sorted batch into decode and prefill spans. It plans the paged wrapper with the query offsets, KV offsets, page IDs, last-page lengths, GQA head counts, model scale, and causal flag. It passes K/V views and writes the output slice. It also uses FlashInfer for decode. Compare decode latency separately. [Mixed-row routing](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L1580-L1605) · [Paged wrapper plan](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L1892-L1922) · [Native decode wrapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L1486-L1526) · [Native forward](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L2365-L2457)

## PyTorch prefill with stock Triton decode

The fallback uses the CUDA `EFFICIENT_ATTENTION` backend in torch 2.14.0. Its source instantiates an aligned FP16 CUTLASS SM75 kernel for head size 128. The SM75 FP16 specialization uses tensor operations. Availability still depends on the installed CUDA torch build. The prototype forces this backend so a T4 measurement cannot silently count the math backend. [Generated SM75 forward](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernels/cutlassF_f16_aligned.cu#L124-L142) · [Tensor operation class](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h#L145-L160) · [PyTorch build and dtype checks](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L1098-L1125)

| vLLM 0.34 field | Meaning in this implementation |
|---|---|
| `query_start_loc` | Cumulative token offsets on the device. Difference of adjacent offsets is the row’s query length. The common builder also supplies `query_start_loc_cpu`. |
| `seq_lens` | Current total KV length per row, including the scheduled chunk. Prefix length equals KV length minus query length. V2 supplies `seq_lens_cpu_upper_bound`, exact outside async speculative decode. The plugin uses stock Triton for speculative configurations. |
| `block_table` | Row of logical-to-physical page IDs, from common `block_table_tensor`. Read only the first ceiling(KV length / page size) entries and trim the final page. |
| `slot_mapping` | Flat cache write slots for new tokens. The attention layer calls the inherited cache writer before attention. Prefix lookup uses the block table. |
| `max_query_len`, `max_seq_len`, `num_actual_tokens` | Batch values. The latter can include padding in FULL. V2 supplies unpadded counts for eager and PIECEWISE. Output slicing uses row boundaries. |

Sources for the table are the [Triton metadata and length definitions](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L62-L93), [builder field mapping](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L233-L263), [host-length contract](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backend.py#L450-L454), [V2 input construction](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_states/default.py#L178-L198), and [cache write ordering](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/attention/attention.py#L568-L610).

The plugin builds row slices once per attention metadata group. Adjacent single-token rows share one original Triton call with query offsets rebased to zero. Zero-length rows produce no work. A multi-token row with a fresh prompt uses its incoming K/V. A cached chunk gathers only its live pages. vLLM exposes the cache as logical `[page, kv_head, slot, 2 * head_dim]` with K and V packed in the last dimension. The plugin transposes the page view before gathering. It treats each local KV head as a batch item and expands a singleton head axis to the four GQA heads with stride zero. This saves physical K/V head copies. PyTorch passes head strides to CUTLASS. A cached 8,192-token row at TP2 needs about 16 MiB for its packed gather per layer invocation. The cost of this gather and a launch per prefill row are the main reasons to prefer native paging. [Row split and builder](/home/homelab/.t3/projects/soup-devops-task/attn_plugin/turing_attn.py:35) · [Fallback forward](/home/homelab/.t3/projects/soup-devops-task/attn_plugin/turing_attn.py:112) · [PyTorch stride handling](https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/transformers/cuda/attention.cu#L1915-L1931)

For square attention the plugin sets `is_causal=True`. For a cached chunk it supplies `causal_lower_right(q_len, kv_len)` and leaves `is_causal=False`. Query index `i` sees key index `j` when `j <= kv_len - q_len + i`. On an eligible efficient kernel PyTorch sends this mask type directly to CUTLASS and avoids a dense mask. Ordinary rectangular `is_causal=True` uses upper-left alignment and would hide part of the prefix. [Plugin SDPA call](/home/homelab/.t3/projects/soup-devops-task/attn_plugin/turing_attn.py:96) · [PyTorch lower-right dispatch](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/nn/attention/bias.py#L216-L276)

Install the plugin from the project root into the vLLM environment visible to both TP workers. The shell example assumes the model is at `/tmp/models/int8`. The same flags apply to the native experiment by selecting `FLASHINFER` in the patched install.

```sh
python -m pip install --no-deps ./attn_plugin
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve /tmp/models/int8 --tensor-parallel-size 2 --dtype half \
  --kv-cache-dtype auto --enable-prefix-caching --enable-chunked-prefill \
  --max-num-batched-tokens 2048 --attention-backend CUSTOM --enforce-eager
```

The package declares the `vllm.general_plugins` entry point `turing_attn:register`. Its callback calls `register_backend(AttentionBackendEnum.CUSTOM, "turing_attn.TuringBackend")`. vLLM loads general plugins in the engine and workers. If you already set the `VLLM_PLUGINS` allowlist, include `turing_attn`. For the Python API use `attention_config={"backend": "CUSTOM"}`. This uses the registry without replacing the stock implementation in each process. [Registration](/home/homelab/.t3/projects/soup-devops-task/attn_plugin/turing_attn.py:209) · [Packaging](/home/homelab/.t3/projects/soup-devops-task/attn_plugin/pyproject.toml) · [Plugin discovery](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/plugins/__init__.py#L16-L42) · [Registry override](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/registry.py#L385-L425) · [CLI flag](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1122-L1130)

**CUDA graphs.** Stock Triton declares `ALWAYS`. The plugin lowers that to `UNIFORM_SINGLE_TOKEN_DECODE`. Replay for pure one-token decode can use the stock Triton forward. Data-dependent prefill must execute outside FULL capture. Start with `--enforce-eager`. Then remove it and use `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` for full decode graphs and eager mixed/prefill, or `FULL_AND_PIECEWISE` with the standard attention split points. In PIECEWISE mode the attention call executes eagerly while surrounding model regions can replay. A forward-only monkeypatch that leaves `ALWAYS` would misrepresent graph support. [Stock declaration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L96-L99) · [Stock piecewise comment](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/triton_attn.py#L623-L630) · [Graph mode resolution](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/compilation.py#L1557-L1582)

**Validation status.** The plugin built and installed locally. A CPU torch 2.14.0 harness used the wheel’s metadata dataclass, a decode stand-in, and CPU SDPA math. It exercised nonconsecutive pages, partial last pages, cached and fresh chunks, two separate decode spans, an empty row, padding sentinels, all 16 Q heads, and both HND and NHD cache layouts. Maximum absolute error against explicit FP32 attention rounded to FP16 was 0.001953125 for each layout. This checks the row logic and mask. The T4 CUTLASS dispatch, real vLLM decode, TP2 worker startup, graph replay, and speed remain unmeasured here.

For the T4 comparison, keep TP2, the token budget, model, prompt IDs, cache dtype, and graph mode fixed. Include a cold prompt, a prefix cache hit that leaves more than one query token, and a mixed batch. Compare per-row attention outputs or logits before timing. Inspect the trace for `fmha_cutlassF_*sm75` or the native paged FlashInfer kernel and time the whole step after warm-up. Record decode latency separately. The repository’s current standalone probe uses **32/8 heads on one card** and times SDPA after head replication and FlashInfer on contiguous single prefill. Those numbers answer a different question from end-to-end TP2 paged prefill. [Probe shapes and timing boundary](/home/homelab/.t3/projects/soup-devops-task/kaggle/attn/attnprobe.py:31)
