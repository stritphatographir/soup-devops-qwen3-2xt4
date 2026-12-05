<img src="evidence/assets/icon.svg" width="64" height="64" alt="">

# Qwen3 inference on two NVIDIA T4 GPUs

**Submitted main build:** `SUB-8B v6` (`stack-short-w8head-w4draft-tp1`, `soup-tools` v36). It supersedes `SUB-8B v4` (`+195.1` cold, 3-seed paired median `+182.0`) and the `v34` fallback (`SUB-8B v3`: `+172.9` cold, 3-seed paired median `+177.1`).

| Run | Basis | Published score | Same-worker paired | Quality (pub 300 / hidden 1k) | Ready |
|---|---|---:|---:|---|---:|
| **`SUB-8B v6`** (cold, submitted) | Fresh Kaggle worker, seed 1 (`soup-tools` v36) | **+202.7** | — | **220/300** (`73.3%`) / — | **437 s** (`425.2 s` launcher) |
| **`trial-8b-speed-1`** (`draft-tp1-bt4096`) | Same-worker A/B vs `v4-draft-w4`, seed 311 | **+207.6** | — *(+1.0 vs `control-w4`)* | **222/300** (`74.0%`) / — | 281 s |
| **`trial-8b-push210-2`** (`v4-draft-w4`) | Same-worker paired, seed 293 *(stock FP16 `+7.2`)* | **+204.5** | **+183.9** | **221/300** / **780 vs 784 (`−0.4 pp`)** | 274 s |
| **`SUB-8B v4`** (cold, prior release) | Fresh Kaggle worker, seed 1 (`soup-tools` v35) | **+195.1** | — | **222/300** (`74.0%`) / — | **300 s** (`288.3 s` launcher) |
| **`v4` 3-seed paired median** | Seeds `251` (`+188.0`), `167` (`+181.7`), `293` (`+182.0`) | **+202.4** median | **+182.0** median | `221–222/300` / **`−0.8` to `+0.1 pp`** | — |

The submitted `SUB-8B v6` build combines six 8-bit transformer blocks, 30 four-bit Intel AutoRound blocks, an 8-bit target output layer, the Humming SM75 linear backend, our data-free **W4-body / W8-head** RTN Red Hat EAGLE3 draft (`tukhtakhunovamir/soup-draft-rtn4`) with **`draft_tensor_parallel_size=1`** and **`--max-num-batched-tokens 4096`**, and the shorter `[[1,4,3],[5,16,2],[17,4096,1]]` draft schedule with local argmax reduction (zero scored errors across all runs). [Cold v6 score](evidence/results/submit-8b-v6/score.txt) · [Cold v6 verification](evidence/results/submit-8b-v6/verification.json) · [Speed-1 trial](evidence/results/trial-8b-speed-1/draft-tp1-bt4096/score.txt) · [Push210 paired](evidence/results/trial-8b-push210-2/v4-draft-w4/paired-score.txt) · [Cold v4 verification](evidence/results/submit-8b-v4/verification.json) · [Seed 251 paired](evidence/results/trial-superstack/comparison.json) · [Seed 167 paired](evidence/results/trial-superstack-2/comparison.json)

On a fresh Kaggle worker, the Qwen3-30B-A3B submission notebook (v2) was ready **419 s after notebook start** (407.3 s launcher) and scored **+63.9** against the published reference on load seed 1, with **235/300** public questions correct, **935 requests**, and zero errors. The earlier 30B submission scored **+61.6** (ready in 399 s), and Run S scored **+63.3** (ready in 406 s). The kit publishes 30B baseline goodput and leaves baseline quality empty. Its public-reference scores therefore measure the speed part of the bonus. [30B v2 score](evidence/results/submit-30b-v2/score.txt) · [30B v2 verification](evidence/results/submit-30b-v2/verification.json) · [Published 30B baseline](evidence/kit/baseline_30b.json)

The largest gain came from prompt processing (prefill). On Turing (SM75), the tested vLLM Triton attention kernel had no tensor-core path and took **63% of GPU time**. Enabling FlashInfer's tensor-core paged prefill cut that share to **5%**. On the prefill-heavy S2 batch, the median document finished in **80 s**, down from **179 s**. On a separate one-card probe with mixed work, prompt throughput rose from about **640 to 950 tokens/s**.

## Run on Kaggle

The attached `soup-tools` dataset includes an `evidence` folder. Download the dataset and open `evidence/README.md` to follow the links to scripts, timings and measurements. Both submission notebooks save the kit score to `/kaggle/working/score.txt`. After scoring, they record the SHA-256 values of the runtime files and compile cache in `runtime-sha256.txt`.

Open the notebook for the model you want to run. Select **GPU T4 ×2** in a clean session and enable Internet for the pinned weights. Each notebook lists its inputs. [Main 8B notebook](https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-8b-2xt4) · [Bonus 30B notebook](https://www.kaggle.com/code/tukhtakhunovamir/soup-qwen3-30b-a3b-2xt4)

| Kaggle input | What to attach | Purpose |
|---|---|---|
| [tukhtakhunovamir/soup-tools](https://www.kaggle.com/datasets/tukhtakhunovamir/soup-tools) | Dataset | Launcher, router, contest kit and per-model build caches. |
| [tukhtakhunovamir/soup-overlay](https://www.kaggle.com/code/tukhtakhunovamir/soup-overlay) | Notebook output | A 12.2 GB uncompressed site-packages overlay built on the Kaggle GPU image. |
| [tukhtakhunovamir/soup-qwen3-8b-mixed](https://www.kaggle.com/datasets/tukhtakhunovamir/soup-qwen3-8b-mixed) | Dataset, 8B only | Prepared Qwen3-8B weights, hashes, and the CPU build recipe. |
| [tukhtakhunovamir/soup-draft-rtn4](https://www.kaggle.com/datasets/tukhtakhunovamir/soup-draft-rtn4) | Dataset, 8B only | Data-free W4-body / W8-head g128 RTN repack of the Red Hat EAGLE3 draft head (`bench/quant_draft.py --body-bits 4`). |
| [tukhtakhunovamir/soup-wheels](https://www.kaggle.com/code/tukhtakhunovamir/soup-wheels) | Notebook output | Offline wheels for use if the launcher cannot use the overlay. |

The submission notebook locates the attached tools automatically. For a manual launch, change to `/kaggle/input/datasets/tukhtakhunovamir/soup-tools`. Some Kaggle sessions mount the same dataset at `/kaggle/input/soup-tools`. Both layouts contain `serve.py` and `router.py`.

Single command: `python serve.py` (no extra arguments needed for 8B; takes about `300 s` on a clean T4×2 with the inputs above attached). Run **one** command for the chosen model, in a shell cell (`%%bash`).

| Preset | Start command | Served model | Measured time to readiness |
|---|---|---|---|
| Main | `python serve.py` | `qwen3-8b` | **437 s** (`437.2 s`) from a fresh notebook start, including `425.2 s` inside the launcher (`v6`, vs `900 s` limit). [v6 verification](evidence/results/submit-8b-v6/verification.json) |
| Bonus | `python serve.py --preset 30b` | `qwen3-30b-a3b` | **419 s** (`419.1 s`) from a fresh notebook start, including `407.3 s` inside the launcher (`v2`). [30B v2 verification](evidence/results/submit-30b-v2/verification.json) |

The launcher prints `ready` when the router and engine pass their health checks. The endpoint is `http://localhost:8000`. The contest limit is 900 s. The launcher writes timings to `/kaggle/working/serve_timing.json` and logs to `engine.log` and `router.log` in the same directory.

The launcher prepares the weights and environment in parallel. On 8B it copies the mixed target and W8 draft head to local disk, verifies their pinned SHA-256 hashes, repacks the target `lm_head` to W8 on CPU (`~22 s`), and restores both the vLLM AOT compile cache and the Humming SM75 CUBIN cache. On 30B it downloads the target from the pinned Qwen release.

On the fresh `SUB-8B v6` cold run (`soup-tools` v36), the server passed health checks at `425.2 s` (`437.2 s` from notebook start; limit `900 s`) and scored **+202.7** (`S1 163.75`, `S2 6.40`, `S3 14.80`, `S4 132.50`, `220/300` quality). Both GPUs verified `HummingLinearKernel`, ran `draft_tensor_parallel_size=1` and `--max-num-batched-tokens 4096`, matched `12/12` runtime SHA-256 hashes, and returned `0` errors and `0` token-count mismatches across `1,093` requests. Per-card GPU utilization averaged `98.1/98.1%` in S1, `99.5/99.5%` in S2, `94.7/94.7%` in S3, and `97.0/97.2%` in S4 (all ≥ `94.7%`). All six HTTP checks passed (`14` and `17` nonempty SSE events for 32 output tokens). [v6 timings](evidence/results/submit-8b-v6/serve_timing.json) · [v6 GPU util](evidence/results/submit-8b-v6/gpu_util.json) · [v6 HTTP checks](evidence/results/submit-8b-v6/api_check.json)

| Launcher event, seconds from start | 8B P | 8B Q (n-gram control) | 8B R (P's cache) | 30B S |
|---|---:|---:|---:|---:|
| Weights ready | 58.2 | 47.0 | 53.1 | 87.0 |
| Overlay unpacked | 127.2 | 115.2 | 124.6 | 140.5 |
| Cache restored | 129.7 | 123.5 | 128.0 | 141.8 |
| Engine and router ready | **434** | **398** | **302** | **406** |

Times come from the launcher's health checks. [P timings](evidence/results/full-p/serve_timing.json) · [Q timings](evidence/results/full-q/serve_timing.json) · [R timings](evidence/results/full-r/serve_timing.json) · [S timings](evidence/results/full-s/serve_timing.json)

For the 8B n-gram control, add `--spec ngram`. For experiments, `--spec-json` sets the speculative decoding config on 8B. `--engine-args` and `--router-args` pass extra options to vLLM and the router.

From the same tools directory, run the matching kit commands. Save outputs to the writable working directory. The load generator runs S3, S1, S2 and S4 on one server, in that order.

**8B**

```bash
python quality.py --out /kaggle/working/quality.json
python loadgen.py --out /kaggle/working/run.json
python score.py --run /kaggle/working/run.json --quality /kaggle/working/quality.json
```

**30B** (fresh session)

```bash
python quality.py --model qwen3-30b-a3b --out /kaggle/working/quality_30b.json
python loadgen.py --model qwen3-30b-a3b --out /kaggle/working/run_30b.json
python score.py --run /kaggle/working/run_30b.json --quality /kaggle/working/quality_30b.json --baseline baseline_30b.json
```

## Architecture

| Component | Setting and reason |
|---|---|
| Router on port 8000 | One aiohttp process sends requests to one vLLM engine on port 8001. Its shortest-job-first queue estimates work as prompt characters divided by 3.5, rounded up, plus the requested output token budget. Equal estimates use arrival order. Short requests can pass long requests that are waiting for admission. |
| Long-prompt admission | The router counts **new prompt characters**. After a successful chat request, it saves message-prefix hashes in a 4,096-entry least-recently-used (LRU) cache. It subtracts the longest matching prefix from the next prompt. A request with at least **8,000 new characters** qualifies as long. Once eight long requests enter, the next long request waits until the group finishes. |
| Model and memory | vLLM 0.34.0 splits the weights and key/value (KV) cache across both cards with tensor parallelism (TP2). Both presets use FP16 activations, `--max-model-len 16384` and `--gpu-memory-utilization 0.94`. The 8B `v4` preset allows 64 sequences, captures CUDA graphs up to 128 tokens, loads in `3.64 GiB/rank`, and holds **93,184 KV tokens** (up from 82,944 in `v3` after quantizing the target `lm_head` and EAGLE3 draft to W8). The 30B mixture-of-experts weights use INT4. |
| Linear kernels | `--linear-backend humming` selects the Humming SM75 mixed-precision kernel for the W4/W8 target projections, W8 target `lm_head`, and W8 EAGLE3 draft linear layers (verified on both TP ranks; `6.5 MB` SM75 CUBIN cache restored at startup). |
| GPU communication | Both presets use NCCL with `--disable-custom-all-reduce`. On the mixed target with a W8 output layer, stock dispatch raised the same-worker score from +177.6 to +178.1. Its chat goodput fell from 133.50 to 132.25 and its burst goodput fell from 122.50 to 119.50. The leading Red Hat run used NCCL. |
| Attention | `--attention-backend FLASHINFER` selects FlashInfer 0.7.3. Its SM75 prefill kernel reads the paged KV cache and uses Turing tensor cores. The launcher adjusts vLLM's device check and supplies the CUDA driver link needed to compile the kernel. |
| Decode | The W4-body / W8-head RTN Red Hat EAGLE3 head (`soup-draft-rtn4`) runs at `draft_tensor_parallel_size=1` (eliminating PCIe AllReduce during drafting) with `--max-num-batched-tokens 4096` and proposes three tokens at batches 1–4, two at 5–16, and one above 16 (`[[1,4,3],[5,16,2],[17,4096,1]]`). Each GPU finds its best draft candidate locally before exchanging candidates. Qwen3-8B verifies every proposal losslessly. Only batch size controls draft length. The draft layer uses Triton attention; the target uses FlashInfer. The 30B preset disables speculation to preserve KV memory. |
| Startup | The launcher unpacks the overlay when its Python version matches. Its fallbacks are offline wheels, then PyPI. It restores the preset's compile caches and copies cached FlashInfer modules to `flashinfer/data/aot/<name>/<name>.so`. FlashInfer loads them directly without running Ninja. |

[Overlay build script](evidence/kaggle/overlay/overlay.py) · [Launcher](evidence/serve.py) · [Router](evidence/router/router.py) · [Router settings and HTTP interface](evidence/router/README_router.md)

## Public results

Goodput counts requests per minute that finish within the window and meet the scenario's latency limits. The published-reference column uses the kit baseline for that model. The same-worker column uses the stock server measured in that session. The organiser uses the median of three hidden runs for the final.

### 8B finalists against stock FP16 on the same two T4s

We ran the organiser's FP16 server first. Every entry used load seed 83 and the full four scenario windows. Each candidate used the same mixed-precision transformer blocks. It proposed three tokens at batches 1–4, two at 5–32 and one above 32. Each GPU found its best draft token locally before the two GPUs selected the winner. We introduced the deeper schedule and local argmax together after the earlier loaded-drafting test. The head comparison held both settings fixed. [Stock command](evidence/kit/serve_baseline.sh) · [Comparison and per-card measurements](evidence/results/trial-finalists/comparison.json)

| Server, draft head and target output layer | S1 | S2 | S3 | S4 | Public correct / 300 | Practice correct / 1,000, seeds 83 / 113 | Published reference | Same worker |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock FP16 | 52.75 | 3.00 | 2.00 | 55.50 | 226 | 763 / 759 | +0.0 | Reference |
| Mixed, Red Hat draft, FP16 output | 140.50 | 6.40 | 11.60 | 125.00 | 221 | 757 / — | +170.1 | +184.7 |
| Mixed, Zjcxy draft, FP16 output | 134.50 | 6.40 | 10.80 | 120.00 | 221 | 756 / 761 | +160.1 | +174.2 |
| Mixed, Zjcxy draft, W8 output | 133.50 | 6.40 | 11.40 | 122.50 | 223 | 750 / 756 | +163.4 | +177.6 |
| Mixed, Zjcxy draft, W8 output, stock all-reduce | 132.25 | 6.40 | 12.00 | 119.50 | 222 | 752 / 761 | +163.9 | +178.1 |

Switching only the draft head from Zjcxy to Red Hat gained 10.5 points with the FP16 output layer. With the Zjcxy draft, packing the output layer at 8 bits gained 3.4 points. The last row enabled vLLM's stock all-reduce dispatch on the same peer-access worker. All four candidates completed all 64 S2 documents in time. The stock server completed 30 in time. The public reference corresponds to 33. Each candidate had zero scored request errors. [Head comparison](evidence/results/trial-finalists/ranked.json) · [Output-layer CPU byte check](evidence/results/trial-source-build/packed-head-verification.json)

Red Hat's proposed tokens were accepted 70.2% of the time in chat (S1), 53.3% with one user (S3) and 70.2% in bursts (S4). The Zjcxy head on the same target reached 63.6%, 46.9% and 65.3%. These fractions use vLLM counters from complete reporting intervals inside each load. In the Red Hat run, every request that finished within a scenario window met its latency limits. Both cards averaged at least 97.4% utilisation in the required loads. [Red Hat counters](evidence/results/trial-finalists/mixed-blocks+draft-two-at-32+local-argmax+staged/draft_acceptance.json) · [Zjcxy counters](evidence/results/trial-finalists/mixed-blocks+sharegpt+draft-two-at-32+local-argmax+staged/draft_acceptance.json) · [GPU and request measurements](evidence/results/trial-finalists/comparison.json)

To reproduce the same-worker score from the evidence directory, run the original scorer on the saved measurements and the same 1,000 questions.

```bash
r=results/trial-finalists
candidate="$r/mixed-blocks+draft-two-at-32+local-argmax+staged"
python kit/score.py --run "$candidate/run.json" --quality "$candidate/quality-83.json" \
    --baseline "$r/baseline/run.json" --baseline-quality "$r/baseline/quality-83.json"
```

### Drafting under load with mixed weights

We tested the same Red Hat draft head with three proposed tokens at batches 1–4, two at 5–16 and one above 16. The table gives good requests per minute. All four runs used one pair of T4s. Scores in this table use the published FP16 reference. Each run had zero scored errors. [Full results and per-card use](evidence/results/trial-engine/comparison.json)

| Qwen3-8B target and setting | S1 | S2 | S3 | S4 | Correct / 300 | Score |
|---|---:|---:|---:|---:|---:|---:|
| W8 control, drafting at batch one, NCCL | 109.25 | 6.40 | 9.80 | 98.50 | 224 | +128.0 |
| W8 control, stock all-reduce dispatch | 110.00 | 6.40 | 10.20 | 99.00 | 224 | +130.7 |
| Six W8 blocks, 30 W4 blocks, drafting under load | 149.50 | 6.40 | 11.60 | 122.00 | 220 | +174.7 |
| All 36 blocks W4, drafting under load | 150.25 | 6.40 | 12.00 | 124.00 | 217 | +178.0 |

The all-W4 arm finished at the public quality floor. With six W8 blocks, 598 of 630 S1 requests and 244 of 246 S4 requests met all limits within their windows. Both cards averaged at least 97.0% in S1, S2 and S4. The next table shows the effect of those six blocks on a separate 1,000-question draw. [Mixed load](evidence/results/trial-engine/mixed-blocks+draft-under-load/run.json) · [Mixed quality](evidence/results/trial-engine/mixed-blocks+draft-under-load/quality.json) · [All-W4 score](evidence/results/trial-engine/autoround+draft-under-load/score.txt)

### Mixed precision against FP16 on the same worker

We tested whether six 8-bit blocks could recover the accuracy lost with all 4-bit transformer blocks. We ran the stock FP16 server first. All four runs used the same two T4s, load seed 37, full scenario windows and the same 1,000 practice questions. Each candidate used the same router and drafted only at batch size one. The score in the last column uses the measured FP16 goodput and practice accuracy. [Stock launch command](evidence/kit/serve_baseline.sh) · [Measured FP16 run](evidence/results/trial-precision/baseline/run.json) · [Full comparison, including both GPU means](evidence/results/trial-precision/comparison.json)

| Target | S1 | S2 | S3 | S4 | Public correct / 300 | Practice correct / 1,000 | Same-worker score |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Stock FP16](evidence/results/trial-precision/baseline/score.txt) | 55.50 | 3.70 | 2.20 | 55.00 | 226 | 744 | Reference |
| [GPTQ W8 control](evidence/results/trial-precision/control/paired-score.txt) | 112.00 | 6.40 | 10.00 | 100.00 | 224 | 743 | +123.7 |
| [Intel W4](evidence/results/trial-precision/autoround/paired-score.txt) | 121.75 | 6.40 | 12.00 | 111.50 | 217 | 721 | +144.1 |
| [Six W8 blocks and 30 W4 blocks](evidence/results/trial-precision/mixed-blocks/paired-score.txt) | 120.75 | 6.40 | 11.40 | 108.50 | 221 | 744 | +139.6 |

The mixed model answered 23 more practice questions correctly than Intel W4 and gave up 4.5 score points. Compared with FP16, it gained 41 correct answers and lost 41. All four runs had zero scored request errors. Each card averaged at least 95.4% utilisation in S1, S2 and S4 for the mixed model. We used that checkpoint for the loaded-drafting tests. [Mixed output](evidence/results/trial-precision/mixed-blocks/run.json) · [Mixed quality](evidence/results/trial-precision/mixed-blocks/quality-37.json) · [FP16 quality](evidence/results/trial-precision/baseline/quality-37.json)

### December 4 weight comparison

We expected a smaller checkpoint to improve decoding on T4. On the same worker, we ran Intel's fixed 4-bit weights and then our 8-bit control. They shared the same tokenizer vocabulary, load seed, draft head and GPU settings. Intel used the official Qwen chat template. The control kept its checkpoint's template, as in the existing submission. Both completed all four workloads with zero request errors. The scores below use the kit's published FP16 reference.

| Target | S1 | S2 | S3 | S4 | Public quality | Score |
|---|---:|---:|---:|---:|---:|---:|
| [Intel AutoRound W4](evidence/results/trial-autoround/autoround/score.txt) | 117.50 | 6.40 | 11.80 | 107.50 | 217/300 | +147.1 |
| [GPTQ W8 control](evidence/results/trial-autoround/control/score.txt) | 108.00 | 6.40 | 9.60 | 96.50 | 224/300 | +125.3 |

W4 cut median single-user time per output token from 12 ms to 9 ms. The server gained 23,552 KV slots and was ready in 380.5 s from a cold start. The public quality floor was 217 correct answers. Intel calibrated these weights on Pile-10k. We used the published checkpoint and selected Qwen's original tokenizer explicitly. [Intel checkpoint and recipe](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound/blob/f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1/README.md) · [Intel quantisation settings](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound/blob/f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1/quantization_config.json)

### December 4 draft schedule

Large batches can accept verified drafts while enough KV memory remains for the waiting prompts. We kept the 8B target, router, FlashInfer backend and graph limits fixed. The new schedule fit 65,536 KV tokens, compared with 17,408 in the earlier failed run O. The 32-client chat workload gained 26.7% and the burst workload gained 14.1%. All 64 documents met the S2 deadline in both runs.

| Target and schedule | S1 | S2 | S3 | S4 | Public quality | Score |
|---|---:|---:|---:|---:|---:|---:|
| [W8, draft at all batch sizes](evidence/results/trial-int8act/draft-under-load/score.txt) | 134.25 | 6.40 | 9.40 | 109.00 | 225/300 | +148.0 |
| [W8, draft only at batch one](evidence/results/trial-int8act/control/score.txt) | 106.00 | 6.40 | 9.40 | 95.50 | 224/300 | +122.4 |
| [W8A8 activations and weights, draft only at batch one](evidence/results/trial-int8act/w8a8/score.txt) | 117.50 | 6.40 | 8.00 | 105.50 | 224/300 | +127.7 |

### Earlier full runs

| Scenario | 8B P · EAGLE3 | 8B Q · n-gram | 8B R · EAGLE3 | 30B S |
|---|---:|---:|---:|---:|
| S1 · 32 chat clients | 115.25 (×2.11) | 119 (×2.18) | 110.25 (×2.02) | 134.25 (×1.82) |
| S2 · 64 documents at once | 6.4 (×1.94) | 6.4 (×1.94) | 6.4 (×1.94) | 6.4 (×2.37) |
| S3 · one user | 9.4 (×4.27) | 7 (×3.18) | 9 (×4.09) | 10.6 (×0.96) |
| S4 · burst to 64 clients | 102.5 (×1.86) | 104.5 (×1.90) | 96.5 (×1.75) | 118.5 (×1.44) |
| **Score** | **+132.3** | **+122.3** | **+124.0** | **+63.3** |
| Public accuracy (300 tasks) | 74.7% | 75.3% | 74.7% | 79.3% |
| Request errors | 0.0% | 0.0% | 0.0% | 0.0% |

P and Q used the same context, router settings and NCCL flag. EAGLE3 cut median S3 time per output token from 16 to 12 ms. S1 and S4 goodput fell slightly, and all 64 S2 documents still met the limit. Both P and R cleared the 72.33% public accuracy floor. S cleared the +20 speed threshold. The kit lacks a 30B accuracy baseline for the +15 contest bonus. [P score](evidence/results/full-p/score.txt) · [Q score](evidence/results/full-q/score.txt) · [R score](evidence/results/full-r/score.txt) · [S score](evidence/results/full-s/score.txt)

**Mean GPU utilisation.** Each cell shows GPU 0 / GPU 1. The harness sampled each card once per second.

| Scenario | 8B P · EAGLE3 | 8B Q · n-gram | 8B R · EAGLE3 | 30B S |
|---|---:|---:|---:|---:|
| S1 | 97.2% / 97.3% | 96.5% / 96.8% | 97.2% / 97.2% | 98.8% / 98.8% |
| S2 | 97.8% / 97.8% | 98.6% / 98.8% | 97.5% / 97.6% | 98.5% / 98.0% |
| S3 | 89.1% / 90.1% | 94.0% / 94.8% | 89.5% / 90.7% | 98.3% / 98.2% |
| S4 | 94.8% / 94.7% | 94.5% / 94.9% | 95.0% / 94.7% | 97.3% / 96.9% |

[P measurement log](evidence/results/full-p/fullrun.jsonl) · [Q measurement log](evidence/results/full-q/fullrun.jsonl) · [R measurement log](evidence/results/full-r/fullrun.jsonl) · [S measurement log](evidence/results/full-s/fullrun.jsonl) · [Sampling code](evidence/bench/fullrun.py)

## Hypotheses and measurements

The initial probes isolated one cost at a time. The single-user probe used a 300-token prompt and 512 output tokens. The chat probe used 32 clients with fresh prompts of about 1,600 tokens and 250 output tokens. The batch probe sent 64 documents of about 3,500 tokens with 50 output tokens. TPOT means time per output token. In speculation tests, `k` is the maximum number of proposed tokens per step. [Experiment log](evidence/notes/hypotheses.md) · [Probe](evidence/bench/bench.py) · [Profiler](evidence/bench/prof.py) · [Attention probe](evidence/bench/attnprobe.py)

| ID | Hypothesis | Expectation | Result | Numbers |
|---|---|---|---|---|
| H1 | GPTQ INT8 with TP2 preserves accuracy. | Stay close to FP16 and above the public floor. | Confirmed in our full runs. The initial probe established the speed reference. | A: 74.7% accuracy. Probe: S3 TPOT 21.4 ms, S1 146 tokens/s at 197 ms median TPOT, S2 64 documents in 210 s. |
| H2 | A Qwen3-0.6B draft speeds up decode. | Reduce single-user TPOT by 30%. | Met the latency target. Lost throughput as the batch grew. | At k=2, S3 reached 14.8 ms (−31%) and S1 fell to 103 tokens/s (−29%). At k=4, S3 took 15.3 ms, S1 fell to 80 tokens/s (−45%) and S2 took 297 s (+41%). |
| H3 | Red Hat compressed-tensors W4A16 improves speed and preserves quality. | Faster decode and at least 72.33% accuracy. | Failed quality. With a draft it also gave no speed gain over INT8 with a draft. | 71.0% overall. GSM8K 91/100, CRUXEval 72/100, TriviaQA 50/100. S3 TPOT 15.6 ms. |
| H4 | One independent engine per card beats TP2. | Two replicas should match or beat TP2 throughput. | The one-card measurements gave no projected gain on prefill. TP2 led on chat. | INT8 prefill ≈530 tokens/s per card (32 documents in 211 s), TP2 ≈1,070. One-card chat at 16 clients: INT8 60 tokens/s, W4A16 80. Two INT8 replicas project to 120 vs 146 measured on TP2. |
| H5 | Slow prefill leaves T4 compute capacity unused. | Find the main cost behind the initial estimate of ≈8.5 TFLOP/s against a nominal 65. | The 70 W cap limited clocks to 510–555 MHz. Attention consumed most GPU time. Larger prefill chunks and FLEX_ATTENTION did not fix it. | One T4: cuBLAS FP16 ≈20 TFLOP/s sustained, 25 peak in the test. vLLM: 430 tokens/s (≈7 TFLOP/s). Triton attention 63%, Marlin GEMM 34%. Raising the token budget from 2,048 to 8,192 gave 438 tokens/s. FLEX_ATTENTION gave 282 (−35%). |
| H6 | The draft's own KV cache limits capacity on 16 GB cards. | Removing the unsharded draft cache should free memory for target requests. | Confirmed. Draft acceptance alone did not predict loaded throughput. | Target KV capacity fell from 90,112 to 39,936 tokens with the 0.6B draft. Run v0 used 2,048-token chunks. Acceptance at k=1 was 77%. |
| H7 | Admit long documents in groups, then let each group finish. | About 56/64 documents should finish within 207 s on Triton. | The gate helped, but missed the initial target. | A → C: 25/64 → 40/64 on time. S2 good/min rose from 2.5 to 4.0. TPOT fell from 1.8 s to 0.35 s. |
| H8 | Tensor-core paged prefill removes the SM75 attention bottleneck. | Reduce attention time several-fold. | Confirmed with FlashInfer. PyTorch memory-efficient SDPA gave an intermediate result. | SM75 Triton disassembly: 1,030 FFMA, 0 HMMA. Attention fell from 47 s to 2.6 s (63% → 5% of CUDA time). Total CUDA time fell from 74 s to 50 s. Mixed prompt throughput: Triton ≈640, SDPA ≈890, FlashInfer ≈950 tokens/s. Standalone attention at 3,500 tokens took 15.0 ms with SDPA and 4.9 ms with FlashInfer. Triton averaged ≈25 ms per call in the vLLM profile across step shapes. |
| H9 | TP2 communication explains the 51 ms decode step at batch 32. | Estimate the cost of 72 all-reduces. | An independent two-T4 host-memory test gives ≈57 µs per 256 KiB call. The Kaggle transport cost is an estimate. | ≈4 ms per step at that rate. [Communication study](evidence/notes/research_comm_cpu.md) |
| H10 · var2 | Longer n-grams or suffix decoding can speed up one user. | Beat four-token GPU n-grams. | Only the reference ran cleanly in var2. Worker cleanup failed before the k=6, k=8 and suffix tests. | Reference 7.2 good/min, 15 ms per output token. |
| var8 | FP8 KV reduces memory traffic. | Faster decode than FP16 KV. | Rejected. Software conversion on SM75 offsets the bandwidth saving. | At 32 users, FP16 gave 636 tokens/s. FP8 e4m3 gave 615 and e5m2 gave 607. Accuracy was 76.0% and 74.3% respectively. |
| var8 | Longer proposals improve S3. | Beat the k=4 n-gram reference. | Both alternatives lost goodput. | N-gram k=4 gave 7.2 good/min (15 ms/token), k=8 gave 6.8 (17 ms/token), and suffix k=16 gave 6.8 (16 ms/token). |
| var8 | A 16,384-token context can handle longer hidden prompts. | Preserve probe throughput. | Adopted. The synthetic probe showed no cost over 8,192. | 636 tokens/s in decode and 265 tokens/s in the chat probe. [var8 log](evidence/results/var8/variants.jsonl) |
| H11 | Gate long requests on new text after a known chat prefix. | Admit long documents in groups while short follow-ups can pass. | Adopted. At 8,000 new characters, all public S2 documents entered the gate and all S1/S4 requests stayed short. | S1 reached 8,887 total characters but only about 5,600 new characters. All 23 router tests passed. |
| H12 · var9 | EAGLE3 can improve single-user decode. | Beat the best n-gram setting with lossless verification. | Adopted three proposals only at batch size one. | S3 reached 8.8 good/min at 13 ms/token. N-grams gave 7.2 at 15 ms/token. EAGLE3 public accuracy was 74.7%. |
| var9 | Keep EAGLE3 active under load. | Raise decode throughput with 3/2/1 proposals at batches ≤4, 5–16 and >16. | Decode improved, but prefill had to wait. Run O tested the effect on the full load. | 692 tokens/s in decode (+9% over 636). Median time to first token (TTFT) reached 17 s on fresh chat prompts. |
| var9 | Use a DFlash head at batch size one. | Verify a block of proposals per step. | Startup failed. DFlash requires FlashAttention 2 on SM80 or newer. The T4 is SM75. | No throughput result. [var9 log](evidence/results/var9/variants.jsonl) |
| H13 | GPU peer access can change vLLM's choice of all-reduce. | Recover the decode speed lost in run N. | P and Q used forced NCCL. We later tested stock dispatch on the same pair of cards. | N ran about 35% slower than L in the 32-user test on different workers. On one peer-access worker, stock dispatch scored +130.7 and forced NCCL scored +128.0 with W8. [Paired trial](evidence/results/trial-engine/comparison.json) |
| Mixed INT4/INT8 | Quantise selected projections to reduce weight reads. | Save about 0.75 GB per GPU per step (≈17% of weight reads). | Ranked low because the quality margin is narrow. These are estimates. | The recipe puts 43.5% of projection weights at 4 bits. [Study](evidence/notes/research_int4.md) · [Prepare](evidence/quant/prepare.py) · [Evaluate](evidence/quant/eval.sh) |
| Scheduling | Favour short jobs as burst load falls. | Reduce work on requests that finish after the cutoff. | The simulator found no goodput gain from the tested policies. Keep full concurrency for short work. | It reproduced both L rates within 2%. S1 simulated/measured was 131.25/131.5 good/min. S4 was 111.5/113.0. [Study](evidence/notes/research_scheduling.md) · [Simulator](evidence/sim/schedule.py) |
| var10 | Engine settings change S1/S4 goodput. | Find a cheaper step with 2,048 vs 4,096 vs 8,192 batched tokens, and a smaller CUDA graph set. | No speed gain. 8,192 tokens hurt S4. The smaller graph set doubled KV capacity at equal speed. | Same machine, S1/S4 good/min: control 113.5/100.5, 4,096 111.5/100.0, 8,192 111.0/**81.0**, graphs ≤128 + 64 seqs 111.5/98.5 (KV 67,584 tokens). [var10](evidence/results/var10/variants.jsonl) |
| var12 | Marlin FP16 reduction (a rival's change) speeds up INT8 GEMM. | Faster decode at equal quality. | No effect on our stack. | Control vs FP16 reduce: S1 115.0 vs 115.0, S4 102.5 vs 102.5, S3 9.2 vs 9.0; accuracy 75.0%. [var12](evidence/results/var12/variants.jsonl) |
| var12 | FlashInfer's draft metadata rebuild slows S3. | Put only the draft head on Triton attention. | Adopted. Small S3 gain and more KV. | S3 9.2 → 9.4 good/min in the same session (V and SUB-8B v2: 9.8). KV 34,816 → 44,032 tokens. Full Triton: also 9.4. [var12](evidence/results/var12/variants.jsonl) |
| var13 | Async scheduling or one draft token at batches 2–4 helps. | Shorter host gaps or faster small batches. | No effect. The engine result is stable within ±0.5 good/min on one machine. | S1/S3/S4: control 117.5/9.2/103.5, async 117.0/9.2/103.0, k=1 at batch 2–4 117.0/9.2/103.0, graphs ≤128 117.0/–/103.0 with S2 64/64. [var13](evidence/results/var13/variants.jsonl) |
| Hidden quality | INT8 weights keep the 3-point margin on the hidden split. | Stay within 1 point of fp16. | Both practice draws passed. The FP16 baseline ran in a separate Kaggle session. | 1,000 tasks, seeds 1/2: ours 75.6% / 76.1%, fp16 baseline 75.1% / 75.9%. [ours](evidence/results/hq/hq.jsonl) · [baseline](evidence/results/hq2/hq.jsonl) |
| Six W8 blocks | Six higher-precision blocks can recover answers lost with W4. | Stay within three percentage points of stock FP16 with most blocks at W4. | Adopted the six-block checkpoint. | On the same 1,000 questions, stock FP16 and the mixed target each gave 744 correct answers. All-W4 gave 721. With drafting only at batch one, the mixed target scored +139.6 against that worker's FP16. [Paired quality and speed](evidence/results/trial-precision/comparison.json) |
| EAGLE3 under load | Short drafts can help at high concurrency when enough KV memory is free. | Increase S1 and S4 goodput while keeping all 64 documents on time. | Adopted batch-dependent drafting. | On one worker the W8 control scored +122.4 and the new schedule scored +148.0 against the published baseline. S1 rose from 106.00 to 134.25 good requests/min. S4 rose from 95.50 to 109.00. [Control](evidence/results/trial-int8act/control/score.txt) · [Loaded drafting](evidence/results/trial-int8act/draft-under-load/score.txt) |
| Draft KV update | When the schedule requests zero draft tokens, updating only the draft KV cache could save work. | Match the stock cached keys and values before measuring speed. | The numerical check failed on both GPU ranks. The worker restored the stock path. | The mismatch occurred on a mixed batch of four requests and 238 tokens. The +128.0 run used the stock fallback. [Trial result](evidence/results/trial-engine/comparison.json) |
| Deeper drafting and local argmax | At batch 32, two proposals fit within the 128-token graph limit. Each GPU can reduce the draft scores locally before exchanging candidates. | Improve loaded decoding and keep all 64 documents on time. | The combined setting passed all four loads on the mixed target. | Red Hat reached 140.50 / 6.40 / 11.60 / 125.00 good/min. The same-worker FP16 score comparison gave +184.7. [Measured settings and scores](evidence/results/trial-finalists/ranked.json) |
| Draft training mix | A second EAGLE3 head trained on English and Chinese ShareGPT conversations could match Red Hat on English requests. | Match Red Hat's draft acceptance and goodput. | Kept Red Hat. | The Zjcxy head scored +174.2 against Red Hat's +184.7. S3 acceptance fell from 53.3% to 46.9%. Both gave 221/300 correct. [Same-worker head comparison](evidence/results/trial-finalists/comparison.json) |
| Output-layer precision | Reading an 8-bit output layer should reduce decode time. | Improve single-user and burst throughput without crossing the quality floor. | Adopted on both Zjcxy and Red Hat `stack-short`. | Zjcxy: S3 `10.8 → 11.4`, S4 `120.0 → 122.5` (`+3.4` pts). Red Hat `stack-short` → `stack-short-w8head` (seed 251): paired `+180.9 → +188.0` (**+7.2**), pub `+189.8 → +197.2`, 1k quality `756` vs `755`. [Seed 251](evidence/results/trial-superstack/comparison.json) · [Script](evidence/bench/quant_lm_head.py) |
| Humming SM75 backend (5 Dec) | Humming mixed-precision kernels beat Marlin on SM75 W4/W8 GEMMs. | Faster decode at equal quality. | Adopted. | Seed 131 paired `+177.1 → +183.2` (**+6.1**), pub `+179.3 → +185.4`. S1 `149.75 → 156.0`, S3 `11.6 → 12.0`. Quality `763/1,000` vs `770/1,000` (`−0.7 pp`); greedy 3/4 exact match. [Comparison](evidence/results/trial-humming/comparison.json) · [Greedy](evidence/results/trial-humming/greedy-comparison.json) |
| W8 EAGLE3 draft (5 Dec) | Repacking the Red Hat EAGLE3 draft to GPTQ v1 W8 g128 cuts `565 MB/rank/step` at `k=3`. | Higher S3 goodput with lossless target verification. | Adopted. Zero acceptance loss. | Seed 131 paired `+177.1 → +186.9` (**+9.9**), pub `+179.3 → +189.2`. S3 `11.6 → 13.4` (`+15.5%`), S1 `149.75 → 151.75`. Acceptance S3 `51.59%` vs `51.46%` FP16. Quality `762/1,000`. [Comparison](evidence/results/trial-humming/comparison.json) · [Script](evidence/bench/quant_draft.py) |
| Root cause: `down_proj.qweight` (5 Dec) | Standard GPTQ RTN8 export fails to load in vLLM EAGLE3 (`down_proj.qweight`). | Fix loader mismatch without patching vLLM source. | Solved via explicit `modules_in_block_to_quantize` matching runtime fused prefixes (`self_attn.qkv_proj`, `mlp.gate_up_proj`, `model.fc`, `lm_head`) because `Eagle3LlamaForCausalLM` starts at `layer_id=36` with empty `packed_modules_mapping`. | Zero-patch repack implemented in [quant_draft.py](evidence/bench/quant_draft.py). |
| `short` vs `wide` draft schedule (5 Dec) | Shorter or wider draft schedule under load beats `[[1,4,3],[5,32,2],[33,4096,1]]`. | Higher S1 and S4 goodput. | `short` `[[1,4,3],[5,16,2],[17,4096,1]]` adopted; `wide` (`k=3` up to 32, graph cap 192) rejected. | Seed 197 paired: release `+165.7`, `short` **+171.2 (+5.5)** (S1 `148.75 → 157.0`, S4 `131.5 → 132.5`), `wide` **+161.5 (−4.2)** (S1 `146.75`, S4 `126.5`). [Comparison](evidence/results/trial-schedules/comparison.json) |
| `k=4` at batch 1–4 (5 Dec) | Adding a 4th proposal with the 2× faster W8 draft lifts S3 further. | Higher S3 on `stack-short`. | Negligible change; kept `k=3`. | Seed 251: `+188.6` vs `+189.8` pub; seed 167: `+203.1` vs `+203.2` pub (S3 `14.4` on both). [Seed 167](evidence/results/trial-superstack-2/comparison.json) |
| Stacked `v4` multi-seed (5 Dec) | Combining Humming + W8 draft + `short` + W8 target `lm_head` holds across fresh seeds and cold start. | Beat `+172.9` cold / `+177.1` paired with safe quality margin. | Confirmed across 3 fresh paired seeds. | Published: `+195.1` cold (`v4`, `300 s`, `222/300`), `+197.2` (s251), `+203.2` (s167), `+202.4` (s293). Audited 3-seed paired median **+182.0** (`+188.0`, `+181.7`, `+182.0`; 1k quality `−0.8` to `+0.1 pp`). |
| W4-body EAGLE3 draft & tight schedule (5 Dec) | Quantizing the EAGLE3 draft body (`fc`, `layers.0`) to W4 while keeping draft `lm_head` W8 cuts draft bandwidth without hurting acceptance; disabling speculation at batch `>=33` tests high-batch overhead. | Lift S3/S1/S4 on same worker vs `v4-control`. | Adopted `v4-draft-w4` (`soup-draft-rtn4`); rejected `v4-tight-sched`. | Seed 293 paired: `v4-draft-w4` `+182.0 → +183.9` (**+1.9** paired; `+202.4 → +204.5` pub; S3 `15.2 → 15.6`, 1k quality `780` vs `784`, `−0.4 pp`). `v4-tight-sched` dropped to `+176.7` (S4 `130 → 120`). [Summary](evidence/results/trial-8b-push210-2/verified_summary.json) |
| `draft_tp=1`, `bt=4096`, `k=2` S1, & all-W4 draft (5 Dec) | Running the tiny W4 draft locally (`draft_tensor_parallel_size=1`) removes PCIe AllReduce during drafting; `--max-num-batched-tokens 4096` fixes vLLM's 2048 speculative warning; also tested `k=2` at batch `17..32` and W4 draft `lm_head`. | Faster S1/S3/S4 with zero target quality risk. | Adopted `draft-tp1-bt4096`; rejected `sched-k2-s1` and `draft-all-w4`. | Seed 311 same-worker vs `control-w4` (`+206.6`): `draft-tp1-bt4096` **+207.6** (`+1.0`, S1 `164.75`, S3 `15.00`, `222/300`); `draft-all-w4` `+205.2` (S3 acc `50.1% → 48.7%`); `sched-k2-s1` `+203.8` (S1 `−4.5`). [Winner](evidence/results/trial-8b-speed-1/draft-tp1-bt4096/score.txt) |

### Full contest runs

Each scenario cell gives **good/min (× baseline)**. Runs E and I stopped during startup, before any requests. [Experiment log](evidence/notes/hypotheses.md)

| Run | Hypothesis and change tested | Expectation | Result | S1 | S2 | S3 | S4 | Quality | Score |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| v0 | INT8 TP2, 0.6B draft, k=2 (k=1 above batch 4), memory 0.90. | Keep the single-user gain under load. | Ready in 625 s. KV pressure limited S2 prefill to 330–390 tokens/s. | 57.75 (×1.06) | 3.0 (×0.91) | 7.6 (×3.45) | 60.0 (×1.09) | 74.7% | +29.9 |
| A | Remove draft, raise memory to 0.94. | More KV space should help concurrent requests. | 93,184 KV tokens helped chat and bursts. S2 mixed decode with large prefill chunks. Median completion took 238 s. | 65.0 (×1.19) | 2.5 (×0.76) | 5.2 (×2.36) | 68.0 (×1.24) | 74.7% | +23.0 |
| B | A with GPU n-grams at k=4 for all batch sizes. | Recover S3 speed without draft weights. | S3 improved. Chat accepted only 5–30% of proposals. Wasted verification cost S1 and S4 throughput. | 30.75 (×0.56) | 2.0 (×0.61) | 7.0 (×3.18) | 28.0 (×0.51) | 74.7% | 0 |
| C | A with groups of eight long prompts. | Protect decode from new prefill work. | 40 of 64 S2 documents met the limit, up from 25. | 61.75 (×1.13) | 4.0 (×1.21) | 5.0 (×2.27) | 64.5 (×1.17) | 75.0% | +33.4 |
| D | C with FlashInfer on SM75. | Faster prefill should raise loaded goodput. | All 64 S2 documents met the limit. S1 TPOT fell from 108 to 63 ms. S4 fell from 136 to 76 ms. Ready in 715 s. | 117.0 (×2.15) | 6.4 (×1.94) | 5.0 (×2.27) | 101.5 (×1.85) | 74.7% | +105.4 |
| E | D with a 0.6B draft at k=2. | Add the single-user gain to faster prefill. | Startup failed. Only 0.74 GiB remained for KV. The context needed 1.0 GiB. | — | — | — | — | — | No run |
| F · 30B | INT4 TP2 with FlashInfer and group admission. | Beat the separate 30B baseline by at least +20. | Cleared the speed threshold. S3 TPOT was already 10 ms. Ready in 786 s. | 137.5 (×1.86) | 6.4 (×2.37) | 11.4 (×1.04) | 121.0 (×1.47) | 80.0% | **+67.8** |
| G | D with k=4 n-grams only at batch size one. | Speed up S3 and avoid B's load penalty. | S3 TPOT fell from 22 to 15 ms. S1 and S4 gains over D were within session variation. Ready in 752 s. | 127.5 (×2.34) | 6.4 (×1.94) | 7.4 (×3.36) | 111.0 (×2.02) | 75.7% | **+133.1** |
| H | G through the launcher, with offline wheels and cache restore. | Shorten startup and repeat G's score. | Ready in 571 s. S2 and S3 repeated G's goodput despite a cache rebuild. | 123.75 (×2.27) | 6.4 (×1.94) | 7.4 (×3.36) | 109.5 (×1.99) | 75.0% | **+130.0** |
| I · 30B | F through the launcher, with batch-one n-grams. | Improve single-user latency on the bonus model. | Startup failed. CUDA graphs left 0.28 GiB for KV. The context needed 0.38 GiB. | — | — | — | — | — | No run |
| [J · 30B](evidence/results/full-j/score.txt) | Launch F without speculation. | Fit the KV cache and repeat the 30B score. | Ready in 692 s. S3 ran near baseline speed. | 133.25 (×1.81) | 6.4 (×2.37) | 10.4 (×0.95) | 118.5 (×1.44) | 78.3% | **+62.3** |
| [K](evidence/results/full-k/score.txt) | Repeat H and touch the restored cache files. | Skip the rebuild and reproduce 8B goodput. | The harness reported ready at 736.6 s. Ninja still rebuilt the kernels. | 129.5 (×2.38) | 6.4 (×1.94) | 7.2 (×3.27) | 111.5 (×2.03) | 75.0% | **+133.3** |
| [L](evidence/results/full-l/score.txt) | Use the overlay and copy cached FlashInfer modules into its AOT directory. | Shorten startup and retain 8B goodput. | Ready in 367 s. Engine initialisation took 111 s. | 131.5 (×2.41) | 6.4 (×1.94) | 7.2 (×3.27) | 113.0 (×2.05) | 75.0% | **+135.1** |
| [M · 30B](evidence/results/full-m/score.txt) | Use the overlay and cached modules with the 30B preset. | Shorten startup and retain 30B goodput. | Ready in 377 s. All 64 S2 documents met the limit. | 136.5 (×1.85) | 6.4 (×2.37) | 11.2 (×1.02) | 120.0 (×1.45) | 78.0% | **+66.5** |
| [N](evidence/results/full-n/score.txt) | 8B EAGLE3 at batch one, 16k context, prefix gate. | Improve S3 and accept longer prompts. | On this P2P machine vLLM chose custom all-reduce. Decode fell to 520–560 tokens/s from 806–852 in L at the same point. | 78.75 (×1.44) | 6.4 (×1.94) | 7.2 (×3.27) | 83 (×1.51) | 75.0% | **+84.8** |
| [O](evidence/results/full-o/score.txt) | Dynamic EAGLE3 under load, NCCL. | Keep the higher decode rate from var9. | Rejected this configuration. It had 17,408 KV slots. Of 466 S1 requests, 67 missed first-token latency and 32 finished late. In S4, 111 of 207 in-window requests missed first-token latency. The run did not isolate the effect of the draft schedule. | 91.75 (×1.68) | 6.4 (×1.94) | 9 (×4.09) | 48 (×0.87) | 75.3% | **+82.7** |
| [P](evidence/results/full-p/score.txt) | EAGLE3 at batch one, forced NCCL, 16k context, prefix gate. | Improve S3 without starving prefill. | First EAGLE3 submission preset. KV capacity was 34,816 tokens. Peak use was 90.4% with zero preemptions. Ready in 434 s. | 115.25 (×2.11) | 6.4 (×1.94) | 9.4 (×4.27) | 102.5 (×1.86) | 74.7% | **+132.3** |
| [Q](evidence/results/full-q/score.txt) | P with k=4 GPU n-grams at batch one. | Compare draft methods in the same window. | KV capacity was 66,560 tokens. S3 fell to 7.0 good/min. P led by 10.0 points. | 119 (×2.18) | 6.4 (×1.94) | 7 (×3.18) | 104.5 (×1.90) | 75.3% | **+122.3** |
| [R](evidence/results/full-r/score.txt) | Repeat P with P's compile cache. | Check startup with a matching cache. | Ready in 302 s. All 64 S2 documents met the limit. | 110.25 (×2.02) | 6.4 (×1.94) | 9 (×4.09) | 96.5 (×1.75) | 74.7% | **+124.0** |
| [S · 30B](evidence/results/full-s/score.txt) | 30B with forced NCCL, 16k context and speculation off. | Clear the 30B speed threshold. | Ready in 406 s. All 64 S2 documents met the limit. | 134.25 (×1.82) | 6.4 (×2.37) | 10.6 (×0.96) | 118.5 (×1.44) | 79.3% | **+63.3** |
| [SUB-8B](evidence/results/submit-8b/soup-qwen3-8b-2xt4.log) | The exact submission notebook: one `serve.py` command, then the kit. | Prove the submitted path works end to end. | Ready in 298 s. Zero request errors. | 117 (×2.15) | 6.4 (×1.94) | 9.2 (×4.18) | 102.5 (×1.86) | 75.0% | **+132.5** |
| [SUB-30B](evidence/results/submit-30b/soup-qwen3-30b-a3b-2xt4.log) | The exact bonus notebook with `--preset 30b`. | Prove the bonus path works end to end. | Ready in 399 s. Zero request errors. | 132.75 (×1.80) | 6.4 (×2.37) | 10.4 (×0.95) | 117 (×1.42) | 79.0% | **+61.6** |
| [V](evidence/results/full-v/score.txt) | Draft head on Triton attention, `--max-num-seqs 64`, CUDA graphs ≤128 tokens. | Keep speed, double KV capacity, help S3. | Second 8B submission preset. KV capacity was 74,752 tokens. Ready in 414 s (new graph sizes missed the old cache). | 109.25 (×2.00) | 6.4 (×1.94) | 9.8 (×4.45) | 97 (×1.76) | 74.3% | **+127.3** |
| [SUB-8B v2](evidence/results/submit-8b-v2/soup-qwen3-8b-2xt4.log) | The submission notebook with V's settings and compile cache. | Verify this notebook version end to end. | Ready in 280 s. Zero request errors. | 109.75 (×2.01) | 6.4 (×1.94) | 9.8 (×4.45) | 99.5 (×1.81) | 74.3% | **+128.9** |
| [SUB-8B v3](evidence/results/submit-8b-v3/score.txt) | Mixed 8B (6 W8 / 30 W4), FP16 head, Red Hat EAGLE3 (3/2/1), local argmax, `soup-tools` v34. | Verify the selected 8B submission cold. | Ready in 306 s (295.4 s launcher). 12/12 runtime hashes, 4/4 AOT cache hits, zero errors. | 145.25 (×2.66) | 6.4 (×1.94) | 11.6 (×5.27) | 124.0 (×2.25) | 73.3% (220/300) | **+172.9** |
| [SUB-8B v4](evidence/results/submit-8b-v4/score.txt) | `stack-short-w8head`: Humming backend, W8 target `lm_head`, W8 Red Hat EAGLE3 draft (`soup-draft-rtn8`), `short` schedule `[[1,4,3],[5,16,2],[17,4096,1]]`, `soup-tools` v35. | Verify the stacked build cold on a fresh T4 pair. | Ready in 300 s (288.3 s launcher). 12/12 hashes, 4/4 AOT hits, Humming CUBIN hit, GPU ≥ 95.0%, zero errors. 3-seed paired median `+182.0` (`+188.0`, `+181.7`, `+182.0`). | 158.25 (×2.90) | 6.4 (×1.94) | 14.2 (×6.45) | 129.0 (×2.35) | 74.0% (222/300) | **+195.1** |
| [SUB-8B v6](evidence/results/submit-8b-v6/score.txt) | Final submitted build (`soup-tools` v36): `v4` + W4-body/W8-head EAGLE3 draft (`soup-draft-rtn4`) + `draft_tensor_parallel_size=1` + `--max-num-batched-tokens 4096`. | Verify the `+207.6` zero-quality-risk winner cold on a fresh T4 pair. | Ready in 437 s (425.2 s launcher; limit 900 s). 12/12 runtime hashes, Humming on ranks 0–1, GPU ≥ 94.7% (S1/S2/S4 ≥ 97.0%), 1,093 requests, zero errors, zero token mismatches. | 163.75 (×3.00) | 6.4 (×1.94) | 14.8 (×6.73) | 132.5 (×2.41) | 73.3% (220/300) | **+202.7** |
| [SUB-30B v2](evidence/results/submit-30b-v2/score.txt) | Bonus 30B notebook with `soup-tools` v34 and `--preset 30b`. | Verify the 30B bonus path cold on v34. | Ready in 419 s (407.3 s launcher). 12/12 runtime hashes, GPU ≥ 98.3%, zero errors. | 135.0 (×1.83) | 6.4 (×2.37) | 10.6 (×0.96) | 119.5 (×1.45) | 78.3% (235/300) | **+63.9** |

**T/U — context length is not the cause.** T (8,192 tokens) and U (16,384 tokens) ran in the same window. S1 was 115.25 vs 112.25 good/min, S4 102.5 vs 99.0, S3 9.2 vs 9.0 (no quality run). Both had the same KV cache (34,816 tokens). The 3% gap is inside session noise. We keep 16,384 tokens as a safety margin for longer hidden prompts. The lower S1 in P/Q/R/T/U (110–119 vs 124–131 in G/H/K/L) comes from slower Kaggle machines in that time window. U was ready in 310 s.

### What did not work and why

| Test or assumption | Expectation | Failure and correction | Evidence |
|---|---|---|---|
| Enable GPU in notebook metadata. | Kaggle starts the GPU image with Internet. | The first account received a CPU image and had no Internet. Switching to a phone-verified account enabled the GPU runs. | 0 visible GPUs and a CPU-only PyTorch build. |
| Filter the weight download by filename. | The selected files include everything chat needs. | The filter omitted the Jinja chat template. Added `*.jinja` to the download patterns. | Every chat request in probe v1 returned HTTP 400. |
| Terminate the shell between probe configurations. | The next probe starts with a fresh engine. | Terminating the shell left its vLLM child serving later configurations. The probe now starts a new process group and stops it with `killpg`. | Later probe v1 configurations reached the first engine. Those comparisons were discarded. |
| Clear GPU memory between sweep variants with `pkill -f`. | Stop every old worker before the next test. | The pattern matched its own shell and stopped cleanup early. vLLM also renames its workers to `VLLM::Worker_TP*`. The sweep now scans `/proc`, skips its own processes, stops GPU owners and waits for memory to clear. | var2 left 12.46 GiB occupied per GPU. Later variants failed with CUDA out-of-memory errors. |
| Retry a stuck Kaggle GPU queue. | The queued notebook should start when a slot opens. | The CLI lacked a cancel command. We deleted the stuck private experiment notebooks and pushed fresh copies with new slugs. | The replacement var8 run started and produced measurements. |
| Read profiler stdout after the command exits. | The pipe closes at exit. | The `nvidia-smi -l` child kept the pipe open. Redirected its output to a file and stopped its process group. | The first profile hung for 40 min. |
| Enable the SM75 backend and link with `-lcuda`. | FlashInfer can compile against the installed driver. | The versioned library existed, but the linker needed `libcuda.so`. Guessing a system path also failed. The launcher resolves the loaded driver and creates a private link in `LIBRARY_PATH`. | The first attempt failed with `cannot find -lcuda`. Run D started with the fix in 715 s. |
| Touch restored FlashInfer objects after pip install. | Ninja reuses the sampling and paged-prefill kernels. | Ninja ≥1.10 compares input timestamps with output timestamps saved in `.ninja_log`. The new headers were newer than the recorded outputs. Touching the objects left the log unchanged. Copying the modules into FlashInfer's AOT directory bypassed Ninja. | K still spent about 4 min rebuilding kernels. In L, a separate JIT warmup took 69 s. Its cache was then saved. |
| Install from offline wheels. | Local wheels give a consistent startup time. | Offline pip took 216–302 s across sessions. The launcher now unpacks packages built on the Kaggle GPU image. | Overlay unpack finished at 111 s in L and 151 s in M. |
| Combine FlashInfer and a draft LLM on 8B. | Both fit with an 8,192-token context. | Draft KV, workspace and extra CUDA graphs exhausted the KV budget. The final 8B preset fits the one-layer EAGLE3 head. | Run E: 0.74 GiB available, 1.0 GiB required. |
| Enable model-free speculation on 30B. | Avoiding draft weights leaves enough KV space. | The mixture-of-experts CUDA graphs still left too little memory. The final 30B preset disables speculation. | Run I: 0.28 GiB available, 0.38 GiB required. |

## Contest rules

- One mixed-precision Qwen3-8B checkpoint produces every main-track answer. It verifies every EAGLE3 proposal. The bonus serves Qwen3-30B-A3B.
- All requests to a preset use the same weights, quantisation and generation policy. The router passes the caller's original JSON to vLLM, including temperature, thinking mode, `max_tokens` and `ignore_eos`. With `ignore_eos=true`, the kit checks for exactly the requested token count.
- Long-prompt admission uses estimated new characters and current load. Queue order uses total prompt length, requested output length and arrival order. Batch size alone controls the 8B proposal count. Prompt topic, temperature, streaming mode and scenario identity do not select a generation path.
- The router supports streaming and non-streaming `POST /v1/chat/completions` and `POST /v1/completions`, plus `GET /v1/models` and `GET /health`. It forwards generated SSE data as it arrives, including the final usage record when requested and the end marker.
- Both GPUs perform inference. On the submitted `SUB-8B v6` cold run, per-card means were `98.1/98.1%` in S1, `99.5/99.5%` in S2, `94.7/94.7%` in S3, and `97.0/97.2%` in S4. On `SUB-30B v2`, per-card means were `100.0/100.0%` in S1, `99.5/99.0%` in S2, `98.4/98.4%` in S3, and `98.3/98.6%` in S4 (all ≥ `94.7%` vs the `50%` contest minimum). [8B v6 GPU util](evidence/results/submit-8b-v6/gpu_util.json) · [30B v2 GPU util](evidence/results/submit-30b-v2/gpu_util.json)

## Weights and provenance

The launcher verifies the prepared 8B target and W8 draft checkpoints against their pinned hashes, repacks the 8B target `lm_head` to W8 deterministically on CPU via [quant_lm_head.py](evidence/bench/quant_lm_head.py), and downloads the 30B target at its exact pinned revision. [8B model and tokenizer hashes](evidence/8b-weight-sha256.json) · [Draft revision and hashes](evidence/serve.py) · [Draft W8 build script](evidence/bench/quant_draft.py)

Run `python bench/quant_candidate.py --from-qwen mixed-blocks` to rebuild the 6-W8/30-W4 target on CPU, `python bench/quant_lm_head.py mixed-blocks head-mixed-blocks` to pack the W8 target output head, and `python bench/quant_draft.py redhat-draft-source redhat-draft-w4 --body-bits 4` to rebuild the W4-body / W8-head EAGLE3 draft (`soup-draft-rtn4`). The model datasets include scored `config.json` and `runtime.sha256` files. [Target build script](evidence/bench/quant_candidate.py) · [W8 head script](evidence/bench/quant_lm_head.py) · [Draft quant script](evidence/bench/quant_draft.py) · [Source build](evidence/results/trial-source-build/source-build.json) · [Byte comparison](evidence/results/trial-source-build/verification.json)

| Preset | Origin and format | Pinned checkpoint |
|---|---|---|
| 8B target | Qwen3-8B. Six W8 blocks (`{0,1,6,16,34,35}`) and W8 `lm_head` use data-free symmetric RTN8 (`group_size=128`). The other 30 blocks use Intel AutoRound W4 (512 Pile-10k sequences). Activations use FP16. | [Original Qwen revision](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [Intel AutoRound release](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound/tree/f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1) · [RTN8 recipe](https://www.kaggle.com/code/yankudashov/soup-qwen3-8b-rtn8-preparation?scriptVersionId=377126954) |
| 8B draft head | Red Hat's one-layer EAGLE3 head (Apache-2.0), repacked data-free to GPTQ v1 W4 body / W8 `lm_head` g128 on its 9 linear weights via [bench/quant_draft.py](evidence/bench/quant_draft.py) (`tukhtakhunovamir/soup-draft-rtn4`). `embed_tokens`, norms, `d2t`, and `t2d` remain unquantized. | [RedHatAI/Qwen3-8B-speculator.eagle3 @ 08610ffa01dd9f16731fe8f627b85905b6aa51c4](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/tree/08610ffa01dd9f16731fe8f627b85905b6aa51c4) |
| 30B | Qwen's official GPTQ 4-bit checkpoint of Qwen3-30B-A3B. It is also the checkpoint in the bonus baseline. | [Qwen/Qwen3-30B-A3B-GPTQ-Int4 @ 9b534e4318b7ebc3c961a839f13eb18b1833f441](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/tree/9b534e4318b7ebc3c961a839f13eb18b1833f441) · [Original Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) |

Red Hat trained the head with the `speculators` library on `Aeala/ShareGPT_Vicuna_unfiltered` and `HuggingFaceH4/ultrachat_200k`. We used the published weights without training or fine-tuning. The model card leaves the UltraChat split unspecified. The contest load generator reads `data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet`. The release-era Qwen loader fixed the split prefix to `train`. The model card does not link a per-checkpoint training command. [Pinned model card](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/08610ffa01dd9f16731fe8f627b85905b6aa51c4/README.md) · [Release-era loader](https://github.com/vllm-project/speculators/blob/c2518c3287a681d777cda58bc98bab2bdf19cdac/research/eagle3/ge_data/qwenultrachat.py#L20-L33) · [Contest dataset manifest](evidence/kit/contest.json)

In their 3 December ruling, the organisers permitted EAGLE3 heads under lossless verification. Qwen3-8B checks every proposed token. The verifier uses the deployed target weights and the caller’s sampling settings. The stock FP16 run supplies the quality reference. Public accuracy was 74.7% in P and R, compared with 75.0–75.3% in the no-speculation references. The ruling also requires a public download, disclosure of the source and training data, and exclusion of the contest evaluation sets from training (UltraChat test_sft, GovReport test, GSM8K test, CRUXEval and TriviaQA validation). [Organisers' ruling in the experiment log](evidence/notes/hypotheses.md)

## Third-party code and licences

| Component | Use | Source and licence |
|---|---|---|
| vLLM 0.34.0 | Inference engine and OpenAI-compatible server | [vLLM · Apache-2.0](https://github.com/vllm-project/vllm/blob/v0.34.0/LICENSE) |
| FlashInfer 0.7.3 | Tensor-core paged attention | [FlashInfer · Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/LICENSE) |
| Humming 0.1.19 | SM75 mixed-precision linear kernels (`--linear-backend humming`) | [vllm-project/humming · Apache-2.0](https://github.com/vllm-project/humming/blob/v0.1.19/LICENSE) |
| PyTorch | Tensor operations and compilation | [PyTorch · BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| aiohttp | Async HTTP router and streaming transport | [aiohttp · Apache-2.0](https://github.com/aio-libs/aiohttp/blob/master/LICENSE.txt) |
| Hugging Face Hub | Pinned snapshot downloads | [huggingface_hub · Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |
| Qwen3 weights | Main and bonus models | [Qwen3-8B · Apache-2.0](https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE) · [Qwen3-30B-A3B · Apache-2.0](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE) |
| Intel AutoRound W4 weights | Quantized projections in 30 transformer blocks | [Intel model card · Apache-2.0](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound/blob/f2dad8d2c5d7e118b345ef6aa83576c7c555c8a1/README.md) |
| Yan Kudashov’s RTN8 recipe | Source of the rounding method for the other six blocks. The first experiment used his version 1 weights. | [Public preparation notebook](https://www.kaggle.com/code/yankudashov/soup-qwen3-8b-rtn8-preparation?scriptVersionId=377126954) · [Version 1 weights · Apache-2.0](https://www.kaggle.com/datasets/yankudashov/soup-qwen3-8b-rtn8/versions/1) |
| Red Hat and Zjcxy EAGLE3 draft heads | Paired draft-head experiment. Each publisher labels its pinned checkpoint Apache-2.0. | [Red Hat card](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/blob/08610ffa01dd9f16731fe8f627b85905b6aa51c4/README.md) · [Zjcxy card](https://huggingface.co/Zjcxy-SmartAI/Eagle3-Qwen3-8B-zh/blob/8a22ef407556c79e4ff5684d3001c1f9bd189e05/README.md) |

The launcher changes one line in vLLM's FlashInfer backend. In `supports_compute_capability`, it changes the minimum from `DeviceCapability(8, 0)` to `DeviceCapability(7, 5)`. The upstream issue concerned paged prefill on Turing. The measured runs above used FlashInfer 0.7.3 on that path. [vLLM device check](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L692-L706) · [FlashInfer issue #3620](https://github.com/flashinfer-ai/flashinfer/issues/3620)
