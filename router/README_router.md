# Async vLLM router

Run the router on the contest port. Start each vLLM server on its own port with the same served model name, for example `--served-model-name qwen3-8b`. The router forwards the caller's model name and generation settings in the original JSON body. It needs Python 3.11+ and aiohttp 3.9+.

From the project root, start a router for one tensor-parallel backend with this command.

```sh
python router/router.py --backends tp2=http://127.0.0.1:8001 --policy single
```

For two replicas with independent prefix caches, use both labels.

```sh
python router/router.py --backends g0=http://127.0.0.1:8001,g1=http://127.0.0.1:8002 \
  --policy prefix --prefix-skew 2 --long-chars 8000 --long-prefills 2
```

## HTTP interface

| Method and path | Behavior |
|---|---|
| POST `/v1/chat/completions`, POST `/v1/completions` | Forward JSON requests up to 32 MiB. Preserve response status, application headers and body, including backend errors, SSE comments, content, usage and `[DONE]`. |
| GET `/v1/models` | Forward the first backend's model list. Try the next backend on a connection failure. |
| GET `/health` | Probe every backend in parallel with a 3 s deadline. Return each result by label. Return 200 if all pass and 503 otherwise. |
| GET `/router/stats` | Return queue depth, admissions, router 429s, retries, failures and per-backend load. Latency p50 and p95 cover the latest 4,096 handled completions, in seconds, including queue time. |

The router copies SSE body blocks as they arrive. A long stream releases its prefill slot at the first nonempty chat content or completion text. A role record or heartbeat keeps the slot occupied. Non-streaming requests hold their prefill slot through the full response. The in-flight slot stays occupied for the full request in both modes.

Each upstream request uses a fresh connection. The connector has no connection-count limit. The router waits for upstream body bytes before sending SSE headers. If the connection fails before the client receives a response, the router can replay the body once to a different backend. An admitted retry can wait for a slot even if the external queue is full. A failure after streaming starts aborts the downstream connection. A client disconnect cancels its queue entry or closes its upstream request. As with any replay, a backend can have started generation before the connection failed.

## Settings

Each flag also has an environment variable. Use the flag name in uppercase and replace hyphens with underscores, for example `BACKENDS`, `MAX_INFLIGHT` or `QUEUE_MAX`. CLI values take precedence.

| Flag | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `0.0.0.0`, `8000` | Listen address and port. |
| `--backends` | `tp2=http://127.0.0.1:8001` | Comma-separated `label=base_url` entries. Use the backend root URL. |
| `--policy` | `least` | Select `least`, `prefix`, `single` or `adaptive`. |
| `--long-chars` | 8000 | Count characters across the prompt or message contents. At this length the long gate applies. Set to 0 to disable it. |
| `--long-prefills` | 2 | Maximum simultaneous long prefills per backend. Set to 0 to disable the gate. |
| `--max-inflight` | 1024 | Maximum active completion requests per backend. Set to 0 for unlimited. |
| `--queue-order` | `sjf` | Sort by estimated prompt tokens plus requested output tokens. Estimate one prompt token per 3.5 characters. Break ties by arrival order. Choose `fifo` for arrival order alone. Both modes skip a job while its eligible backends have no free slot. |
| `--queue-max` | −1 | Maximum waiting requests. −1 permits an unlimited queue. With 0, return 429 as soon as a request must wait. A router 429 includes `Retry-After: 1`. |
| `--prefix-skew` | 2 | Under `prefix`, permit this many extra active requests on the preferred backend compared with the least busy eligible backend. −1 disables the load comparison. Capacity limits still apply. |
| `--adaptive-threshold` | 1 | Under `adaptive`, choose the latency group while the active count **before admission** is at or below this value. Above it, choose the throughput group. |
| `--latency-group`, `--throughput-group` | empty | Comma-separated labels for adaptive routing. Both groups must have members. Each backend belongs to exactly one group. |
| `--connect-timeout` | 5 | Upstream connection timeout in seconds. Generation and queue waits have no router deadline. |

**Least** selects the backend with the lowest sum of estimated remaining tokens across active requests. It breaks ties by active count, then configuration order. Each request starts with its estimated prompt tokens plus its output budget. As an SSE stream decodes, the router counts raw data markers to estimate emitted tokens. Non-streaming requests retain their estimate through completion. These estimates affect scheduling only.

**Prefix** uses rendezvous hashing over the system message and first user message. Later turns keep the same preferred replica. Plain completions use the prompt as the hash input. When the preferred backend reaches a cap or exceeds the configured skew, the router chooses the eligible backend with the fewest active requests.

**Single** sends normal traffic to the first configured label. Additional labels can handle a retry. **Adaptive** uses the least-work rule within the selected group. For example, add `--policy adaptive --latency-group g0 --throughput-group g1 --adaptive-threshold 1` to a two-backend command. With the default threshold, a request arriving at zero or one active request goes to the latency group.

## Verification

Run these commands from the project root. The fake backend needs no GPU or model weights.

```sh
uv run --no-project --python 3.11 --with aiohttp --with pytest --with pytest-asyncio \
  python -m pytest -q -o asyncio_default_fixture_loop_scope=function router/tests
uv run --no-project --python 3.11 --with aiohttp python router/tests/benchmark.py
```

The Linux benchmark runs the client, backend and router in separate processes on loopback. It warms both paths, alternates their order, and runs five batches on each. Each batch starts 64 concurrent streams with 400 output tokens each. The backend writes once per token and waits 2 ms between tokens. The client checks the full body, including usage. Router CPU time is the sum of process user and system time from `/proc` during the five routed batches, divided by 128,000 output tokens.

On the local host with Python 3.11.18, the median batch took 1.102 s direct and 1.021 s through the router. The router used 4.150 CPU-seconds for 128,000 tokens, or **32.42 µs per output token**. These times measure the fake backend's loopback workload. Kaggle GPU performance requires a separate run.
