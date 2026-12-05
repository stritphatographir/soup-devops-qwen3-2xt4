# Soup DevOps Contest Submission Packet (2x NVIDIA T4)

> **Status:** Local draft only. All Kaggle notebooks and datasets stay **private** until you approve publication.
> Refresh numeric and hash fields from verified local receipts with:
> `python3 submission/sync_submission.py` (or verify with `python3 submission/sync_submission.py --check`).

## 1. Participant and Submission Links `[FILL / AUTO-SYNC]`

| Field | Value |
|---|---|
| Contest | Soup DevOps Contest: Inference on Two GPUs (Cohort 2) |
| Deadline | 6 December 2026, 21:00 Astana time (UTC+5) / 16:00 UTC |
| Participant name / TMA handle | `[FILL: participant name and Telegram/TMA handle]` |
| Public GitHub repository (optional) | `[FILL: public GitHub repository URL, or "All code and evidence are in tukhtakhunovamir/soup-tools"]` |
| Main 8B Kaggle notebook (required) | `https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-8b-2xt4` (`[FILL: confirm Public, v6, +202.7 cold]`) |
| Bonus 30B Kaggle notebook (optional, +15) | `https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4` (`[FILL: confirm Public, v2, +63.9 cold]`) |
| Tools and evidence Kaggle dataset | `https://www.kaggle.com/datasets/tukhtakhunovamir/soup-tools` (`[FILL: confirm Public, v37]`) |
| Prepared 8B weights Kaggle dataset | `https://www.kaggle.com/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed` (`[FILL: confirm Public, v2]`) |
| Prepared W4/W8 EAGLE3 draft dataset | `https://www.kaggle.com/datasets/tukhtakhunovamir/soup-draft-rtn4` (`[FILL: confirm Public, v1]`) |
| Site-packages overlay (notebook output) | `https://www.kaggle.com/code/tukhtakhunovamir/soup-overlay` (`[FILL: confirm Public]`) |
| Offline wheels fallback (notebook output) | `https://www.kaggle.com/code/tukhtakhunovamir/soup-wheels` (`[FILL: confirm Public]`) |
| Official contest kit | `https://www.kaggle.com/datasets/gefghfhrgbnrtbrtbrt/devops-contest-inference-2xt4` |
| Agreement with contest terms | `[FILL: Confirmed — Soup may use the submitted solution per Section 5 of the specification]` |

## 2. Verified Performance and Receipt Summary

<!-- AUTO-SYNC:START -->
### Verified Score and Readiness Summary `[AUTO-SYNC]`

| Track and run | Receipt source | Score | Public quality (300) | Practice quality (1,000) | Ready (notebook / launcher) | Min GPU (S1/S2/S4) | Errors |
|---|---|---:|---|---|---|---:|---:|
| 8B cold (`submit-8b-v6`, seed 1) | `results/submit-8b-v6` | **+202.7** (published) | 220/300 (73.3%) | — | 437.2 s / 425.2 s (limit 900 s) | 97.0% | 0 (1093 req) |
| 8B paired finalist (`mixed-blocks+draft-two-at-32+local-argmax+staged`, seed 83) | `results/trial-finalists/ranked.json` | **+184.7** same-worker (+170.1 published) | 221/300 (73.7%) | 757/1,000 vs 763/1,000 FP16 (-0.6 pp, seed 83) | Same-worker session | 97.4% | 0 (968 req) |
| 30B bonus cold (`submit-30b-v2`, seed 1) | `results/submit-30b-v2` | **+63.9** (published) | 235/300 (78.3%) | — | 419.1 s / 407.3 s (limit 900 s) | 98.3% | 0 (935 req) |

### Scenario Goodput and Per-Card GPU Utilisation `[AUTO-SYNC]`

| Scenario | 8B cold good/min | 8B cold GPU 0 / 1 | 8B paired good/min | 8B paired GPU 0 / 1 | 30B cold good/min | 30B cold GPU 0 / 1 |
|---|---:|---|---:|---|---:|---|
| S1 | 163.75 | 98.1% / 98.1% | 140.50 | 98.2% / 98.3% | 135.00 | 100.0% / 100.0% |
| S2 | 6.40 | 99.5% / 99.5% | 6.40 | 98.9% / 99.3% | 6.40 | 99.5% / 99.0% |
| S3 | 14.80 | 94.7% / 94.7% | 11.60 | 95.4% / 95.3% | 10.60 | 98.4% / 98.4% |
| S4 | 132.50 | 97.0% / 97.2% | 125.00 | 97.4% / 97.6% | 119.50 | 98.3% / 98.6% |

### Receipt and Runtime Hash Audit `[AUTO-SYNC]`

| Check | 8B cold (`submit-8b-v6`) | 30B cold (`submit-30b-v2`) |
|---|---|---|
| API checks (`api_check.json`) | 6/6 PASS (`qwen3-8b`, SSE 14/17 events) | 6/6 PASS (`qwen3-30b-a3b`, SSE 32/32 events) |
| Token-count mismatches (`ignore_eos=true`) | 0 | 0 |
| Runtime hashes (`runtime-sha256.txt`) | 12/12 verified (manifest `3207c37cd048`) | 12/12 verified (manifest `8110d321a02b`) |
| `serve.py` SHA-256 | `b1b47b34c2b95fa8` | `5843a63a85dc3352` |
| `router.py` SHA-256 | `94300cb9bc7e736f` | `94300cb9bc7e736f` |
| `stage_weights.py` SHA-256 | `ea6fb6f65bbe9ff6` | `ea6fb6f65bbe9ff6` |
| Preset cache tarball SHA-256 | `caches_8b.tgz`: `c1895affa589b809` | `caches_30b.tgz`: `0e07a7280c621e5e` |
| Runtime settings match (`runtime-match.json`) | PASS (AOT direct loads: 0/0) | PASS (cache events: 2) |
<!-- AUTO-SYNC:END -->

## 3. Judge-Facing Summary (Plain English)

We built an OpenAI-compatible inference server for `Qwen3-8B` (main track) and `Qwen3-30B-A3B` (bonus track) on two NVIDIA T4 GPUs (Turing SM75, 16 GB VRAM per card, PCIe interconnect).

### Key Results

- **Main track (`qwen3-8b`):** On a fresh Kaggle T4 x2 worker, the submission notebook (`SUB-8B v6`, `soup-tools` v37) started in **437.2 s** (`425.2 s` launcher; limit 900 s) and scored **+202.7** against the published FP16 baseline (seed 1), with **0 errors** across **1,093 requests** and **220/300 (73.3%)** public accuracy (floor 72.3%).
- **Same-worker paired checks (`qwen3-8b`):** Across three fresh 1,000-question seeds, the `v4` base achieved an audited 3-seed paired median of **+182.0** (`+188.0`, `+181.7`, `+182.0`; 1,000-Q accuracy `−0.8` to `+0.1 pp` vs stock FP16). Upgrading to the W4-body/W8-head EAGLE3 draft (`soup-draft-rtn4`) lifted paired score to **+183.9** (`+204.5` published, `780/1,000` vs `784/1,000` FP16 = `−0.4 pp`, seed 293), and adding `draft_tensor_parallel_size=1` + `--max-num-batched-tokens 4096` reached **+207.6** on seed 311 (`0` errors).
- **Bonus track (`qwen3-30b-a3b`):** On a fresh Kaggle T4 x2 worker, `SUB-30B v2` started in **419.1 s** and scored **+63.9** against the published 30B baseline (pass threshold +20), with **0 errors** across 935 requests and **235/300 (78.3%)** public accuracy.
- **Both GPUs under real load:** In S1, S2 and S4, mean `nvidia-smi` utilisation stayed at or above **97.0%** on both cards for 8B (`98.1/98.1%`, `99.5/99.5%`, `97.0/97.2%`) and **98.3%** on both cards for 30B (minimum required: 50%).

### Where the Gains Came From

1. **Tensor-core prefill on Turing (largest gain):** On SM75, vLLM's default Triton attention kernel used no tensor cores (`0 HMMA`) and took **63%** of GPU time. Patching one compute-capability check in vLLM (`8.0 -> 7.5`) and linking `libcuda.so` enabled FlashInfer 0.7.3 paged prefill on Turing tensor cores. Attention fell to **5%** of CUDA time, and all **64/64** S2 documents finished in time.
2. **Mixed-precision 8B target + CPU W8 `lm_head` + Humming SM75:** Keeping six sensitive transformer blocks in data-free RTN8 (W8), 30 blocks in Intel AutoRound W4, and repacking the untied target `lm_head` to W8 on CPU (`bench/quant_lm_head.py`, `+7.2` paired pts) with `--linear-backend humming` (`+6.1` paired pts, SM75 CUBIN cache restored at startup) matches FP16 accuracy while cutting decode weight traffic.
3. **Quantized local EAGLE3 speculative decoding:** The Red Hat one-layer EAGLE3 draft head is repacked data-free to W4 body / W8 `lm_head` (`tukhtakhunovamir/soup-draft-rtn4`, `bench/quant_draft.py`), runs locally at `draft_tensor_parallel_size=1` (eliminating PCIe AllReduce during drafting) with `--max-num-batched-tokens 4096`, and uses the `[[1,4,3],[5,16,2],[17,4096,1]]` schedule with local argmax reduction. `Qwen3-8B` verifies every token losslessly.
4. **Prefix-aware SJF router and long-prompt admission gate:** An `aiohttp` router on port 8000 fronts vLLM on port 8001, estimates new prompt characters with a 4,096-entry prefix LRU cache, and admits long documents (`>= 8,000` new characters) in groups of eight.
5. **Fast cold startup:** The launcher prepares weights and environment in parallel, unpacks a prebuilt Python site-packages overlay, and restores precompiled FlashInfer AOT modules, `torch.compile`, and Humming SM75 CUBIN caches.

### Contest Rule Compliance

- All requests use the same weights, quantisation, and generation policy. Only batch size controls draft length. Prompt topic, temperature, streaming mode, and scenario identity do not branch generation.
- `chat_template_kwargs: {"enable_thinking": false}`, `ignore_eos=true`, `max_tokens`, and `stream_options.include_usage` pass straight through to vLLM. Every scored request returned the exact requested token count (`0` mismatches).
- Streaming forwards SSE chunks as tokens arrive (verified 14–15 nonempty SSE events on 8B and 32 on 30B for 32-token responses).

## 4. Single-Command Start Verification

Each submission notebook runs on a clean Kaggle **GPU T4 x2** session with **Internet enabled** and two cells: Cell 1 starts the server with one command; Cell 2 runs the official contest kit plus GPU and API verification.

| Track | Single start command | Endpoint and model name | Verified cold startup | Limit |
|---|---|---|---|---|
| Main 8B | `python "$tools_dir/serve.py" --preset 8b` | `http://localhost:8000`, `qwen3-8b` | 437.2 s notebook / 425.2 s launcher (`SUB-8B v6`) | <= 900 s |
| Bonus 30B | `python "$tools_dir/serve.py" --preset 30b` | `http://localhost:8000`, `qwen3-30b-a3b` | 419.1 s notebook / 407.3 s launcher (`SUB-30B v2`) | <= 900 s |

Mount resolution in both notebooks supports both Kaggle layouts automatically:
`/kaggle/input/datasets/tukhtakhunovamir/soup-tools` and `/kaggle/input/soup-tools`.

## 5. Weight Provenance and Third-Party Licences

### Model Weights and Preparation Scripts

| Track / Component | Base model and format | Exact source revision / Kaggle dataset | Preparation script and verification | Licence |
|---|---|---|---|---|
| 8B target (`qwen3-8b`) | `Qwen3-8B` mixed precision: 6 blocks data-free RTN8 (W8), 30 blocks Intel AutoRound W4 (group size 128, calibrated on 512 Pile-10k sequences), FP16 output head and activations | Base: `Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218`; W4: `Intel/Qwen3-8B-int4-AutoRound @ f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1`; Kaggle dataset: `tukhtakhunovamir/soup-qwen3-8b-mixed` | `bench/quant_candidate.py --from-qwen mixed-blocks` (rebuilt byte-for-byte on CPU; all 13 files SHA-256 checked via `8b-weight-sha256.json` and `runtime.sha256`) | Apache-2.0 |
| 8B draft head (EAGLE3) | One-layer EAGLE3 draft head repacked data-free to W4 body / W8 `lm_head` g128 RTN (`bench/quant_draft.py --body-bits 4`, `tukhtakhunovamir/soup-draft-rtn4`; lossless verification by `Qwen3-8B`) | `RedHatAI/Qwen3-8B-speculator.eagle3 @ 08610ffa01dd9f16731fe8f627b85905b6aa51c4` → `tukhtakhunovamir/soup-draft-rtn4` | Data-free CPU repack; SHA-256 verified at startup in `serve.py` | Apache-2.0 |
| 30B target (`qwen3-30b-a3b`) | Official Qwen 4-bit GPTQ MoE checkpoint (same checkpoint as bonus baseline) | `Qwen/Qwen3-30B-A3B-GPTQ-Int4 @ 9b534e4318b7ebc3c961a839f13eb18b1833f441` (derived from `Qwen/Qwen3-30B-A3B`) | Unmodified official checkpoint downloaded at pinned revision in `serve.py` | Apache-2.0 |

### Third-Party Code and Recipes

| Component | Purpose | Licence |
|---|---|---|
| vLLM 0.34.0 (one-line SM75 FlashInfer capability check patch) | Inference engine and OpenAI-compatible API backend | Apache-2.0 |
| Humming 0.1.19 | SM75 mixed-precision linear kernels (`--linear-backend humming`) | Apache-2.0 |
| FlashInfer 0.7.3 | SM75 Turing tensor-core paged prefill attention | Apache-2.0 |
| PyTorch | Tensor runtime and `torch.compile` AOT cache | BSD-3-Clause |
| aiohttp | Async HTTP router, prefix-aware gate, and SSE streaming | Apache-2.0 |
| huggingface_hub | Pinned model snapshot download | Apache-2.0 |
| Yan Kudashov RTN8 preparation recipe (`scriptVersionId=377126954`) | Reference data-free RTN8 rounding method for the 6 W8 blocks | Apache-2.0 |

## 6. Evidence Package Location

The full `README.md` (with the hypotheses table, profiling data, full run history, negative results, and licence links) and all linked evidence files are packaged reproducibly into `kaggle/tools/evidence.zip` via `python3 bench/package_evidence.py --output kaggle/tools/evidence.zip` and attached inside `tukhtakhunovamir/soup-tools`.
