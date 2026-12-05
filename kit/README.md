# DevOps contest: load generator, scoring and baseline

Everything you need to measure your server the same way we will. Runs in a Kaggle notebook with GPU T4 x2.

| File | What it does |
|---|---|
| `contest.json` | Scenarios, windows, thresholds, weights, data versions. The single source of truth for all scripts |
| `loadgen.py` | Load generator: runs scenarios S1–S4 against your server and logs every request |
| `quality.py` | Public quality check: 100 tasks each of math (GSM8K), code (CRUXEval) and facts (TriviaQA) at temperature=0 |
| `score.py` | Computes the score from the load generator log and the quality check result |
| `serve_baseline.sh` | The baseline server your server is compared against |
| `baseline.json` | Baseline numbers: median of three runs in different Kaggle sessions |
| `serve_baseline_30b.sh`, `baseline_30b.json` | Baseline and its numbers for the bonus model Qwen3-30B-A3B |

## How to measure your server

The server listens on `http://localhost:8000` and serves the model under the name `qwen3-8b` (a different name can be passed with `--model`).

```bash
pip install aiohttp transformers pyarrow huggingface_hub
python quality.py --out quality.json      # ~5 minutes
python loadgen.py --out run.json          # ~25 minutes: S3, S1, S2, S4
python score.py --run run.json --quality quality.json
```

`score.py` prints a per-scenario table, the speedup over the baseline and the score. The baseline scores 0; the pass threshold is +20.

For a quick check that everything is wired up, use `--scale-time 0.05 --scale-clients 0.25`: the run takes a couple of minutes, but its score is not comparable.

## How the measurement works

- Answer length is fixed: the load generator sends `max_tokens` and `ignore_eos=true`. An answer shorter than `max_tokens` by `usage` is an error.
- Thinking mode is off: `chat_template_kwargs: {"enable_thinking": false}`.
- A request is useful if it finished within the scenario window and met all the scenario's thresholds. Goodput is the number of useful requests per window. p50 and p95 in the table are for reference.
- A 429 with `Retry-After` is not an error: the client waits and retries; TTFT counts from the first attempt.
- The scenarios run back to back on one running server, without a restart: S3, S1, S2, S4. Caches are not reset between them.
- Errors: 5xx and other HTTP errors, a broken stream, 30 s without new tokens after the first one, a short answer, no `usage`. Before the first token a request may wait until the end of the window; that is not an error.

## Running the baseline yourself

```bash
bash serve_baseline.sh      # install, download weights, start: ~10–15 minutes
```

Then the same three commands. Your baseline numbers may differ from `baseline.json` by 10–20%: Kaggle sessions differ from each other. That is why the pass threshold is +20 and not +1.

## Final run

We run your solution in a clean Kaggle session with the same load generator but other prompts, lengths and seeds, three times; the median counts. In each of these sessions the baseline also runs with the same load generator and the speedup is computed against it: Kaggle machines differ noticeably, especially for a single user (S3), and this keeps the difference out of the score.

```bash
python score.py --run run.json --quality quality.json --baseline baseline_run.json --baseline-quality baseline_quality.json
```

Everything your launch command downloads (Datasets, weights, packages) must open without signing in to your account: the final runs from our Kaggle account.

Quality is checked on 1000 hidden tasks from the same three sources with the same rule: accuracy may be at most 3 percentage points below the baseline's.

## Bonus: Qwen3-30B-A3B

The bonus baseline is the same basic server on the official `Qwen/Qwen3-30B-A3B-GPTQ-Int4`. It serves the model under the name `qwen3-30b-a3b`.

```bash
bash serve_baseline_30b.sh
python quality.py --model qwen3-30b-a3b --out quality_30b.json
python loadgen.py --model qwen3-30b-a3b --out run_30b.json
python score.py --run run_30b.json --quality quality_30b.json --baseline baseline_30b.json
```

The +15 bonus is given if your solution scores +20 or more against this baseline on 30B-A3B under the same rules. The `baseline_30b.json` numbers come from a single session so far.
