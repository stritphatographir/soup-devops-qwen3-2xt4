# Scheduling on two T4 GPUs

**Keep full concurrency for short prefills.** In run L, all 852 requests that finished in time passed every applicable speed limit. The other 41 requests finished after their windows. At the S4 peak, limiting the engine to 48 sequences cost a median 40 good requests/min with first-come, first-served scheduling (FCFS). Shortest-job-first (SJF) cut that loss to 13. Even ideal shortest-remaining-processing-time (SRPT) lost 9.5. A scheduler can reduce work on late requests and still lower the score.

Three changes are worth testing, in this order. The first two numbers are **conditional CPU simulations**. A GPU test must establish whether the stated cost reduction is attainable.

| Experiment | Predicted change in S1 good/min | Predicted change in S4 good/min |
|---|---:|---:|
| Reduce the fixed cost of a loaded engine step by 2 ms, from 22 to 20 ms. Profile host dispatch and TP communication with a full batch. | +4.75 [+4, +5.75] | +4 [+2.5, +5.5] |
| Reduce the cost per uncached prefill token by 10%, from 527 to 474.3 μs. Keep the large token budget. Compare kernels or improve KV reuse and measure the actual processed tokens. | +4.25 [+3.25, +5] | +3.5 [+2, +5] |
| Trial the prefix estimator at 6,000 new characters with groups of eight. This extends group admission to shorter fresh documents. | 0 on public workloads | 0 on public workloads |

Ranges give the minimum and maximum paired delta across five seeds and three engine speeds. Each estimate uses its own baseline. Gains from the first two experiments cannot be added directly. The third has zero public S2 headroom. Its possible benefit on shorter hidden documents needs a shorter-document test. Run M served the separate 30B model. Its S1/S2/S3/S4 goodputs were 136.5/6.4/11.2/120.0. The timing model below applies to 8B only. [Run L](../results/full-l/score.txt) · [Run M](../results/full-m/score.txt) · [Prior engine experiments](hypotheses.md)

## What the kit counts

Each client measures from its first attempt. TTFT ends at the first nonempty content delta. TPOT is the interval between the first and last nonempty content delta divided by completion tokens minus one. E2E ends at stream completion. The public client sets `ignore_eos=true`. The spec requires exactly the requested number of tokens. The public code labels usage ≥ `max_tokens` as `ok`. All 893 L records have exact usage and status `ok`. To score, a record must also have `end <= window` and meet every applicable limit individually, including equality. Percentiles do not enter the score. [Load generator](../kit/loadgen.py) · [Scorer](../kit/score.py)

| Scenario | Client behavior | Window | Limits | Weight |
|---|---|---:|---|---:|
| S1 | 32 independent clients. Each submits its next turn immediately after the previous answer. The client repeats the common system message. It picks a new dialog and clears history before a turn if the dialog is exhausted or history exceeds 1,400 estimated tokens. History counts each user's characters divided by four, rounded down, plus each requested answer length. Outputs are uniform integers from 100 to 400. | 240 s | TTFT ≤5 s, TPOT ≤200 ms | 35% |
| S2 | Prepare and launch 64 documents together. Request 3,000–4,000 document tokens, clipped to the available document, and 30–80 output tokens. There are no replacement arrivals. | 600 s | E2E ≤207 s **from each request's own start** | 25% |
| S3 | One client sends back-to-back single-turn requests of 200–500 input tokens and 512 output tokens. | 300 s | TTFT ≤1 s, TPOT ≤100 ms | 20% |
| S4 | 64 client tasks. At time fraction x the eligible count is floor(64 × 2 × min(x, 1−x)). An idle client with ID below that count sends one request. An ineligible client sleeps 0.2 s and checks again. Busy clients finish after their ID leaves the active set. Each new draw has 70% probability of a system message and a fresh user turn with 100–400 output tokens. Otherwise it has a single turn with 256–512 output tokens. | 120 s | TTFT ≤3 s, TPOT ≤250 ms | 20% |

The generator runs S3, S1, S2, S4 on one engine. It allows streams to drain and sleeps five seconds between scenarios. S2 can return when all tasks finish. It still divides its good count by ten minutes. Its maximum is 6.4/min. A 429 retries the same request after 1–5 s and preserves its original start time. The scorer counts statuses other than `ok` and `timeout` as errors, including short answers, missing usage and stalls. After the first content, 30 s without new stream data can cause a stall. L had zero retries and zero errors. [Configuration](../kit/contest.json) · [Kit guide](../kit/README.md)

For each scenario, divide good requests by window minutes. Divide that rate by its baseline and floor the ratio at 0.1. Take the weighted geometric mean of the four ratios. Multiply by the quality gate Q and by (1 − overall error fraction E). Subtract one, multiply by 100 and floor at zero. Q is one when accuracy is within three percentage points of baseline or better. L gave +135.1 on the public comparison. The final uses different prompts, lengths and seeds, with the median of three same-session comparisons. The spec permits load-aware scheduling and requires identical answer generation across evaluation signals. All proposed decisions use input work, requested output, remaining work or live load. [Scorer](../kit/score.py) · Technical specification, §§4–5 (organisers’ task brief)

## Where L lost goodput

| Scenario | Started | Finished in window | Good | Late (% of starts) | Timing failures among in-window requests | Good/min | Last stream end |
|---|---:|---:|---:|---:|---|---:|---:|
| S1 | 558 | 526 | 526 | 32 (5.73%) | TTFT 0/526, TPOT 0/526 | 131.5 | 249.339 s |
| S2 | 64 | 64 | 64 | 0 (0%) | E2E 0/64 | 6.4 | 117.394 s |
| S3 | 37 | 36 | 36 | 1 (2.70%) | TTFT 0/36, TPOT 0/36 | 7.2 | 305.213 s |
| S4 | 234 | 226 | 226 | 8 (3.42%) | TTFT 0/226, TPOT 0/226 | 113.0 | 125.756 s |

Every applicable timing failure fraction is also **0% across all starts**, including the late records. S2's slowest E2E was 117.272 s, 89.728 s inside the limit. Its median TTFT of 57.967 s reflects the group gate and does not cost points. S1 had exactly one unfinished request per client at the cutoff. Faster service lets those clients submit more turns during the window. S3 gains one good request per additional full 512-token answer before 300 s. [Request log](../results/full-l/run.json)

### Timing over the run

Each cell gives p50 / p95. Rows use **start time** and include late requests, so every issued request appears once. S2 starts fell between 0.1073 and 0.1285 s. For that scenario only, rows use **end time** to show the group progression. Percentiles use the kit's rounded index.

| Scenario, time (s) | Requests | TTFT (s) | TPOT (ms) |
|---|---:|---:|---:|
| S1 0–60 | 151 | 0.310 / 2.224 | 55.0 / 59.5 |
| S1 60–120 | 128 | 0.281 / 0.506 | 57.0 / 59.6 |
| S1 120–180 | 146 | 0.269 / 0.534 | 56.4 / 61.6 |
| S1 180–240 | 133 | 0.271 / 0.487 | 54.6 / 60.0 |
| S2 0–30 | 16 | 15.042 / 22.805 | 122.2 / 208.0 |
| S2 30–60 | 16 | 42.487 / 53.085 | 130.0 / 254.4 |
| S2 60–90 | 16 | 70.136 / 80.763 | 114.5 / 221.1 |
| S2 90–120 | 16 | 102.061 / 113.773 | 168.8 / 251.0 |
| S3 0–75 | 10 | 0.181 / 0.264 | 13.6 / 21.1 |
| S3 75–150 | 9 | 0.236 / 0.260 | 18.3 / 20.4 |
| S3 150–225 | 9 | 0.187 / 0.252 | 14.6 / 21.5 |
| S3 225–300 | 9 | 0.230 / 0.241 | 15.3 / 20.9 |
| S4 0–30 | 57 | 0.206 / 0.441 | 51.6 / 68.2 |
| S4 30–60 | 84 | 0.328 / 0.606 | 75.0 / 83.7 |
| S4 60–90 | 62 | 0.355 / 0.521 | 62.8 / 70.9 |
| S4 90–120 | 31 | 0.237 / 0.506 | 39.2 / 47.7 |

### Cost of the cutoff

The log records first content, last content and final usage. It omits intermediate token timestamps and per-request GPU counters. Two estimates locate tokens relative to the cutoff. The first spreads each request's output uniformly between its own endpoints. The second speeds up its token clock as the number of overlapping streams falls, then normalizes to its known length. The difference measures sensitivity to these two assumptions. Other token timings can fall outside that range.

| Scenario | Output requested by late jobs, through drain | Estimated output on late jobs **before** cutoff, two methods | Estimated share of in-window output on late jobs |
|---|---:|---:|---:|
| S1 | 9,023 | 5,003–5,186 | 3.7–3.8% |
| S2 | 0 | 0 | 0% |
| S3 | 512 | about 256 | 1.4% |
| S4 | 3,255 | 2,426–2,494 | 3.5–3.6% |

The eight late S4 requests started between 107.679 and 114.121 s. They requested 236–504 tokens each. All produced first content before 115 s. The other 226 produced exactly 66,508 tokens. An estimated 761–829 late-job tokens ran **after** the cutoff. Those tokens could not displace an in-window completion. Counting all 3,255 as recoverable in-window work would overstate the opportunity.

Dividing each interval of active decoding equally among its live streams assigns **6.34 of 120 engine wall-seconds** to the eight late streams, or 5.3%. The marginal GPU time saved by omitting a stream depends on which other streams are running. Other sequences in the batch share weight reads and communication. The late requests also contain 2,428 user tokens in the reconstructed prompts. With a warm system prefix, three exact earlier prompt matches and 20 tokens of template/block overhead per request, their modeled prefill costs about **0.9 s**, or **1.4 s** if all three repeats miss. Shared-time and prefill estimates overlap. GPU utilization averaged 95.3%/95.6% across the two devices in S4, but these counters cannot assign GPU cycles to individual requests. [GPU and load summaries](../results/full-l/fullrun.jsonl) · [Engine log](../results/full-l/engine.log)

Even completing all eight would add only 4 good/min **for this fixed set of starts**. A different policy changes the closed-loop clients' later starts. A rule that knows which eight to drop would require future information. The tested policy that uses falling load alone saved late work but lost goodput.

## CPU simulation

The simulator draws from the public UltraChat pools and implements the kit's per-client seeds, output draws, history counter and reset, S4 mix, 0.2 s idle polling, and completion-driven arrivals. It models 10 μs of poll overhead to avoid an artificial poll exactly at the triangular peak. In L, 63 client IDs issued S4 requests. The router model has a waiting queue, an optional inflight cap, and a long-prefill gate that closes when eight long jobs enter and reopens after the last leaves. Short jobs can pass the gate. The engine reserves a token for each decoder, then uses its remaining budget for chunked prefill. Finishing prefill produces the first output token. Jobs continue through drain. Scenario time affects client arrivals and the scorer only. [Client model](../sim/workload.py) · [Simulator](../sim/schedule.py)

### Step cost and fit

For a modeled step containing B sequences emitting a token and P uncached prefill tokens, the cost is **22.00 ms + 0.553 ms × B + 0.527 ms × P**. A decode-only singleton uses 15.51 ms/token, the measured S3 median with n-grams. The mixed-batch intercept is close to the 21 ms non-speculative single-user result. At B=32 the pure decode estimate is 39.7 ms. Adding mixed prefill and client overhead gives a request TPOT near 56 ms. The earlier estimate of 51 ms from 32/[observed tokens/s] also includes load and prefill.

The fit uses 23 interior ten-second S1 samples and 11 S4 samples. Align wall timestamps to the run start and advance by each observed drain plus the five-second gap. Integrate overlapping first-to-last spans in each bin to estimate average B. For logged generation rate g and prompt rate p, fit **1 ≈ a × g/B + b × g + c × p** with positive bounds. The fitted coefficients were 0.02200352, 0.00055289 and 0.00052723 s. The RMS residual was 0.027 seconds per second of engine time. Average B ranged from 31.11 to 31.60 in S1 and from 11.90 to 61.46 in S4. Mean processed prompt rates were 534 and 525 tokens/s. The marginal fit gives about 1,897 prefill tokens/s for the TP2 engine. The 950 tokens/s experiment in the hypothesis log used one T4. S2's mixed ten-second prompt counter sometimes reached 2,365 tokens/s, so the coefficient is an effective fit for chat and burst traffic. [Fit and trace audit](../sim/analyze.py) · [Engine log](../results/full-l/engine.log) · [Hypothesis H8](hypotheses.md)

The request-level TPOT distribution checks the shape of the fitted curve. Group requests by mean number of streaming requests during their first-to-last interval. Measured TPOT p50 rises from **25.8 to 32.3, 46.4, 61.9 and 74.4 ms** for occupancy <8, 8–<16, 16–<32, 32–<48 and ≥48 respectively (7, 18, 44, 64 and 101 requests). S3 p50/p95 was 15.5/20.9 ms with one client. The fit uses a constant 70 ms frontend delay, 3 ms between simulated completion and client resubmission, the tokenizer's user length, preceding assistant output length, and 20 effective extra prompt tokens for template/block mismatch. These estimates approximate the mixed work in the engine counters. They do not reconstruct the engine's actual KV blocks.

| Scenario | L good/min | Sim good/min | Starts L / sim | Late L / sim | TTFT p50 / p95, L → sim (s) | TPOT p50 / p95, L → sim (ms) |
|---|---:|---:|---:|---:|---|---|
| S1 | 131.50 | 131.25 | 558 / 557 | 32 / 32 | 0.280 / 1.299 → 0.291 / 1.179 | 56.0 / 60.7 → 56.0 / 61.4 |
| S4 | 113.00 | 111.50 | 234 / 232 | 8 / 9 | 0.289 / 0.538 → 0.287 / 0.524 | 64.8 / 81.7 → 65.9 / 84.1 |

These are calibration checks against L. Comparable independent 8B runs G/H/K spanned 123.75–129.5/min on S1 and 109.5–111.5/min on S4. The simulator's unscaled seed-1 predictions exceed all three S1 measurements. Seed 1 reuses reconstructed answer **character counts** where available. Other seeds draw from L's character/token ratios. Assistant text, actual KV residence, launch timing, recomputation cost, CUDA graph size changes and GPU clock changes are unknown. The S4 baseline model estimates 2,155 tokens on late jobs before cutoff, below the trace's 2,426–2,494. Use the model for coarse choices. A difference of one or two completions needs a hardware repeat.

### Scheduling comparisons

Each row reports the paired good/min change from the simulated baseline. Values are **median [minimum, maximum]** over seeds 1–5, with all engine costs scaled by 0.94, 1.00 and 1.06. The ranges show variation over these 15 conditions. They carry no assigned probability. All 15 baselines use FCFS, an admission ceiling of at least 64 for short work, an effective scheduled token budget of 2,048 and the raw 10,000-character long gate. SJF orders waiting jobs by requested output. Ideal SRPT can suspend and resume jobs at every step, with retained KV and zero switch cost.

| Effective sequence cap | S1 Δ FCFS / SJF / SRPT | S4 Δ FCFS | S4 Δ SJF | S4 Δ ideal SRPT |
|---:|---|---:|---:|---:|
| 24 | −39 [−51, −28] / −20 [−21.75, −17.5] / −18.25 [−19.75, −15.25] | −91 [−103.5, −84] | −39.5 [−46.5, −34.5] | −35 [−40.5, −31] |
| 32 | 0 / 0 / 0 | −75.5 [−82, −70.5] | −28 [−32, −24] | −23.5 [−29, −20.5] |
| 48 | 0 / 0 / 0 | −40 [−48, −34] | −13 [−17.5, −11] | −9.5 [−12.5, −7.5] |
| 60 | 0 / 0 / 0 | −0.5 [−1, 0] | −2 [−3, −1] | −1 [−1.5, 0] |
| 64 | 0 / 0 / 0 | 0 | 0 | 0 |

For S1 above cap 24 the FCFS range is exactly zero. For SJF and SRPT it is 0 to +0.25/min because simultaneous prefills can change order. With cap 48 in the central S4 run, 69 FCFS completions missed TTFT, versus 27 with SJF and 17 with ideal SRPT. The router may set a static integer `priority=max_tokens` if the engine uses `--scheduling-policy priority`. Lower values run earlier and arrival order breaks ties. This prioritizes waiting requests. A static request field cannot update remaining work after each decode step. vLLM also considers priority when it must preempt running requests for capacity. Charging for lost KV would make preemptive experiments less attractive. L's engine usually reported zero or one waiter in S4. [vLLM 0.34.0 scheduling settings](https://docs.vllm.ai/en/v0.34.0/configuration/engine_args/#--scheduling-policy) · [Request priority](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/openai/chat_completion/protocol.py#L403-L410) · [Engine scheduler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L947-L958)

| Other policy | S1 Δ good/min | S4 Δ good/min |
|---|---:|---:|
| Router admission cap 32 / 48 / 60, shortest requested output first | 0 medians | −28 / −13 / −2. Same ranges as engine SJF above |
| 128-token total step budget | −1 [−2, −0.5] | −1 [−5.5, +0.5] |
| 512-token budget | 0 [−0.5, +0.25] | 0 [−0.5, 0] |
| 1,024-token budget | 0 [−0.25, +0.25] | 0 [0, 0] |
| Prefix gate, 4,000 / 6,000 / 8,000 new characters, K=8 | 0 at all thresholds | 0 at all thresholds |
| Favor short remaining jobs when live load falls | 0 [0, +0.25] | −2 [−3, −1] |

The falling-load experiment activates only at 4–32 live jobs when demand is at least four below its peak in the past ten seconds. It gives each step to the 75% of decoders nearest completion, retains all KV and gives a paused stream a turn after 0.5 s. It admits new prefills immediately. In seed 1 it reduced late-job tokens from **2,155 to 1,144**, but S4 fell from **111.5 to 110.5 good/min**. Delaying a long completion also delays the next chance for that client to submit. FCFS at cap 48 reduced late work even further to 815 tokens while goodput fell to 77.5. No tested length- or load-based reordering beat unrestricted FCFS consistently. On a genuinely overloaded engine that already has a hard cap, SJF is preferable to FCFS in this model. For example, taking their paired median deltas at cap 48 gives a difference of about 27 good/min.

## Prefix-aware long-prefill admission

Reconstruction used the pinned UltraChat and GovReport files and Qwen tokenizer. Pool sizes matched L's loadgen output exactly (22,298 dialogs, 6,404 short prompts, 1,038 S3 prompts, 375 documents). For S1 and S4, match each recorded start to a client's seeded next output length and closest legal wake time. Every requested length matched. Maximum wake mismatch was 22 ms for S1 and 187 ms for S4, within one S4 idle poll. S1 combines the actual user character counts with L's logged output `nchar`. Assistant text is unavailable. Repeated prefixes within a dialog retain identity. Equal assistant text across different clients is conservatively treated as distinct. The reconstruction replays insertion after completion, including warmup from the earlier scored scenarios. The public quality prompts preceding S3 are omitted. The router log lacks per-request admission decisions. [Prompt pool builder](../sim/workload.py) · [Replay](../sim/analyze.py)

Each cell is **raw-long count / prefix-long count**, inclusive of the threshold. The LRU holds 4,096 prefixes.

| Scenario | Requests | 4,000 chars | 6,000 chars | 8,000 chars | 10,000 chars |
|---|---:|---:|---:|---:|---:|
| S1 | 558 | 242 / 1 | 60 / 0 | 5 / 0 | 0 / 0 |
| S2 | 64 | 64 / 64 | 64 / 64 | 64 / 64 | 64 / 64 |
| S3 | 37 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| S4 | 234 | 17 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

**The current 10,000-character gate did not throttle any reconstructed S1 turn in L.** Its largest raw prompt was 8,887 chars. Across all 12 available full-run logs, the reconstructed S1 maximum was 8,976. The S1 new-character maximum in L was 4,096. S4 reached 3,642 new characters. S2 ranged from 13,898 to 23,473. The common system prompt accounts for 1,850 chars (402 tokens). At 6,000 new chars a fresh 6,000–9,999-character document becomes eligible for the eight-job gate, while previously seen chat history can pass. A single long classification does not itself cause any delay. The group must fill before the next long job waits.

### Patch behavior and cost

The supplied patch applies to the original router. To enable the experiment after applying it, pass `--prefix-cache-entries 4096 --long-chars 6000 --long-prefills 8 --long-mode group` to the router. The default cache capacity is zero.

1. At arrival, count content characters with the router's existing functions. For one backend and a chat message list, seed BLAKE2b-128 with canonical JSON of the model and prompt-shaping options, including template options, tools and cache salt. Tool/template changes therefore get a distinct namespace. Unknown extensions fall back to the raw estimate. Text-completion prompts use the existing size path. Multiple backends use the original gate because a single global LRU would mix engine cache states.
2. Feed a newline and each full canonical message object in sequence. JSON escapes embedded newlines. A digest after message j describes the entire ordered prefix through j. Count a match only at a whole message boundary. Deduct the cumulative content characters through the longest match and count the remainder as fresh. On a repeated conversation this leaves the previous assistant answer and the new user turn. Roles, names, fields and content all affect the key. The estimator reads neither generated answers nor intermediate stream chunks.
3. Look up at arrival and refresh LRU hits. Publish the submitted prompt's prefix keys only after an HTTP 200 relay finishes cleanly. Concurrent cold submissions still count as cold. Retain at most 64 digest keys per pending job. Messages after the 64th always count as new. On insertion, evict the least recently used prefix until capacity is satisfied. The patch changes the boolean long-job decision. Queue cost still uses the full prompt length, and the original request bytes go upstream.
4. Cost is linear in serialized prompt bytes for the normal fixed message schema, plus sorting dictionary keys for canonical JSON. Hash once per message with a rolling digest. There is no pairwise re-hashing of prefixes. Large optional tools or unusually complex messages cost more to serialize. Per request, retained digest material is at most 1,024 bytes plus Python object overhead. At 4,096 live entries, a local CPython allocator test measured about **0.76 MB live, 0.84 MB peak** after eviction churn. The LRU holds no prompt or answer text.
5. A CPU microbenchmark of lookup plus insertion with ASCII messages measured **17 μs** for 2,000 chars / 2 messages, **33 μs** for 6,000 / 3, **82 μs** for 24,000 / 1, and **80 μs** for 8,000 / 16. These are minima across four 1,000-call loops on the analysis host. At 2.2 requests/s and 82 μs per request, that is about 0.018% of one core. A simultaneous burst of 64 large documents would take about 5 ms of serialized CPU time at that rate. A direct measurement on Kaggle would establish the cost on its four shared vCPUs. Cache eviction, engine restart and tokenization around message boundaries can make a seen prefix miss in the engine. This hint affects admission only.

The delivered tests apply the patch to a temporary copy. Six tests passed, including actual streaming and non-streaming proxy calls, failure followed by success, exact boundary matching, LRU eviction and namespace separation. All 17 existing router tests also passed against the patched copy. [Patch](../sim/router_prefix_estimator.patch) · [Tests](../sim/test_prefix_estimator.py)

## Reproduce on CPU

From the project root, use a scratch directory for the two public Parquet files, tokenizer and compact pool. The policy sweep requires only Python after the pool exists.

```bash
~/.local/bin/uv run --with pyarrow --with tokenizers python sim/workload.py /tmp/soup-scheduling-data
~/.local/bin/uv run --with scipy python sim/analyze.py --pool /tmp/soup-scheduling-data/pools.json --fit
python3 sim/schedule.py /tmp/soup-scheduling-data/pools.json --seeds 1 2 3 4 5 --speed-factors .94 1 1.06 --json /tmp/soup-scheduling-sweep.json
python3 sim/schedule.py /tmp/soup-scheduling-data/pools.json --policies baseline --fixed-ms 20 --seeds 1 2 3 4 5 --speed-factors .94 1 1.06
python3 sim/schedule.py /tmp/soup-scheduling-data/pools.json --policies baseline --prefill-us 474.3 --seeds 1 2 3 4 5 --speed-factors .94 1 1.06
git apply --check sim/router_prefix_estimator.patch
~/.local/bin/uv run --with aiohttp --with pytest pytest -q sim/test_prefix_estimator.py
```
