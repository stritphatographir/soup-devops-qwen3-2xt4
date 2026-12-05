"""Compare FlashInfer 0.7.3 ordinary decode kernels on one T4 after serving stops."""

import argparse
import json
import math
import statistics
from contextlib import nullcontext
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path


PAGE = 64
Q_HEADS, KV_HEADS, DIM = 16, 4, 128
GRAPH_CALLS, ROUNDS = 8, 6
ATOL, RTOL = 1e-3, 1e-2


def page_table(torch, batch, context):
    # Use full and partial final pages. All requests use independent physical pages.
    lengths = [context - (row * 17) % PAGE for row in range(batch)]
    counts = [(length + PAGE - 1) // PAGE for length in lengths]
    ends = list(accumulate(counts, initial=0))
    indices = torch.randperm(ends[-1], dtype=torch.int32)
    tails = [(length - 1) % PAGE + 1 for length in lengths]
    return lengths, ends, indices, tails


def reference(torch, q, kv, indices, length):
    # GQA keeps four adjacent query heads per KV head. Scores accumulate in FP32.
    k, v = [t.index_select(0, indices).reshape(-1, KV_HEADS, DIM)[:length].float()
            for t in kv]
    grouped = q.float().reshape(KV_HEADS, Q_HEADS // KV_HEADS, DIM)
    scores = torch.einsum("hgd,nhd->hgn", grouped, k) / math.sqrt(DIM)
    return torch.einsum("hgn,nhd->hgd", scores.softmax(-1), v).reshape(Q_HEADS, DIM)


def make_arm(torch, wrapper_cls, tc, workspace, q, kv, indptr, indices, tails, lengths):
    wrapper = wrapper_cls(
        workspace, "NHD", backend="fa2", use_tensor_cores=tc, use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.empty_like(indptr, device=q.device),
        paged_kv_indices_buffer=torch.empty_like(indices),
        paged_kv_last_page_len_buffer=torch.empty_like(tails, device=q.device),
    )
    # 0.7.3 treats None as -1 (automatic). Explicit -1 fails on CUDA-core decode.
    wrapper.plan(indptr, indices, tails, Q_HEADS, KV_HEADS, DIM, PAGE,
                 seq_lens=lengths, q_len_per_req=1, pos_encoding_mode="NONE",
                 sm_scale=DIM ** -0.5, q_data_type=q.dtype, kv_data_type=q.dtype,
                 o_data_type=q.dtype, disable_split_kv=False)
    if wrapper.use_tensor_cores != tc or wrapper.resolved_backend != "fa2":
        raise RuntimeError("Unexpected FlashInfer kernel selection")
    out = torch.empty_like(q)
    for _ in range(3):
        wrapper.run(q, kv, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(GRAPH_CALLS):
            wrapper.run(q, kv, out=out)
    # Poison the output to detect a missed store when we check the replay.
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    return wrapper, out, graph


def run_case(torch, wrapper_cls, workspaces, batch, context):
    lengths, ends, page_ids, tails = page_table(torch, batch, context)
    device = workspaces[True].device
    indices = page_ids.to(device)
    indptr, last, seq_lens = [torch.tensor(v, dtype=torch.int32) for v in (ends, tails, lengths)]
    q = torch.randn((batch, Q_HEADS, DIM), dtype=torch.float16, device=device)
    # vLLM LBNHC packs [K | V] in the last dimension of every token/head.
    packed = torch.randn((ends[-1], PAGE, KV_HEADS, DIM * 2), dtype=q.dtype, device=device)
    kv = packed.split(DIM, dim=-1)
    arms = {}
    for tc in (True, False):
        try:
            arms[tc] = make_arm(torch, wrapper_cls, tc, workspaces[tc], q, kv,
                                indptr, indices, last, seq_lens)
        except Exception as exc:
            raise RuntimeError(f"use_tensor_cores={tc}: {str(exc)[-3500:]}") from exc

    tc_out, cuda_out = [arms[tc][1].float() for tc in (True, False)]
    record = dict(batch=batch, context=context, min_length=min(lengths),
                  total_kv_tokens=sum(lengths))
    if not (torch.isfinite(tc_out).all() & torch.isfinite(cuda_out).all()).item():
        return dict(status="mismatch", reason="Nonfinite replay output", **record)
    ok = torch.allclose(tc_out, cuda_out, atol=ATOL, rtol=RTOL)
    record["pair_max_abs"] = (tc_out - cuda_out).abs().max().item()
    ref_max = 0.0
    for row in (0, batch - 1):
        pages = indices[ends[row]:ends[row + 1]]
        expected = reference(torch, q[row], kv, pages, lengths[row])
        for out in (tc_out[row], cuda_out[row]):
            ref_max = max(ref_max, (expected - out).abs().max().item())
            ok = torch.allclose(out, expected, atol=ATOL, rtol=RTOL) and ok
    record["reference_max_abs"] = ref_max
    if not ok:
        return dict(status="mismatch", **record)

    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    samples = {True: [], False: []}
    for r in range(ROUNDS):
        for tc in ((True, False) if r % 2 == 0 else (False, True)):
            start.record()
            arms[tc][2].replay()
            end.record()
            end.synchronize()
            samples[tc].append(start.elapsed_time(end) * 1000 / GRAPH_CALLS)
    tc_us, cuda_us = [statistics.median(samples[tc]) for tc in (True, False)]
    return dict(status="ok", tc_us=tc_us, cuda_us=cuda_us,
                speedup_cuda_over_tc=tc_us / cuda_us,
                tc_samples_us=samples[True], cuda_samples_us=samples[False], **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also save flushed JSON lines to this file")
    args = parser.parse_args()
    with args.output.open("w") if args.output else nullcontext() as file:
        def emit(row):
            line = json.dumps(row)
            print(line, flush=True)
            if file:
                print(line, file=file, flush=True)

        current = {}
        try:
            import torch

            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
                emit(dict(status="unsupported", reason="Requires an available SM75 CUDA device"))
                return 0
            fi_version = version("flashinfer-python")
            if fi_version != "0.7.3":
                emit(dict(status="unsupported", reason=f"Requires flashinfer-python 0.7.3, found {fi_version}"))
                return 0
            from flashinfer import BatchDecodeWithPagedKVCacheWrapper

            torch.manual_seed(20261204)
            emit(dict(status="setup", gpu=torch.cuda.get_device_name(), flashinfer=fi_version,
                      torch=str(torch.__version__), layout="LBNHC/NHD", page_size=PAGE,
                      q_heads=Q_HEADS, kv_heads=KV_HEADS, head_dim=DIM, q_len=1, dtype="fp16",
                      backend="fa2", graph_calls=GRAPH_CALLS, rounds=ROUNDS, atol=ATOL, rtol=RTOL))
            # Same default workspace capacity as pinned vLLM, per independent plan.
            workspaces = {tc: torch.empty(394 * 1024**2, device="cuda", dtype=torch.uint8)
                          for tc in (True, False)}
            with torch.inference_mode():
                for batch in (16, 32, 64):
                    for context in (512, 2048, 4096):
                        current = dict(batch=batch, context=context)
                        row = run_case(torch, BatchDecodeWithPagedKVCacheWrapper,
                                       workspaces, **current)
                        emit(row)
                        if row["status"] != "ok":
                            return 2
        except Exception as exc:
            # Stop on the first unsupported kernel, JIT failure or CUDA error.
            emit(dict(status="error", error_type=type(exc).__name__, reason=str(exc)[-4000:], **current))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
