# Where the decode step goes on two Kaggle T4s

**Measure the all-reduces before changing the serving preset.** Run L used PyNCCL 2.30.7 for tensor parallelism (TP). Shared host memory (SHM) is the expected NCCL transport, but the saved log stops one level above that decision. An independent two-T4 test with confirmed SHM took **13.63 µs at 8 KiB** and **56.63 µs at 256 KiB**. At those rates, the 72 layer reductions would take about **1.0 ms** and **4.1 ms** per forward pass. This makes communication worth measuring. It also leaves most of the reported 51 ms at batch 32 to explain. Confidence is high in the software path and low in any latency estimate transferred to Kaggle. This was a source review without local GPUs. [Run L, lines 28–37](../results/full-l/engine.log#L28) · [NVIDIA NCCL issue 428, two-T4 shared-memory test](https://github.com/NVIDIA/nccl/issues/428#issuecomment-739106453)

## What the measurements cover

The reported 620 output tokens/s at 32 clients gives 51.6 ms if each step advances exactly 32 requests by one token. The client rate includes admission, prefill, streams and changes in batch size. Run L separately recorded S1 per-request TPOT of 56/61 ms (p50/p95) and 96.4%/96.8% mean GPU utilization. The single-user probe without speculation measured 21.4 ms/token. Run L with speculation measured 16/21 ms in S3. Several tokens can leave a speculative verification step together. Use pure-decode iterations and their actual row counts for the communication comparison. [H1 and H9](hypotheses.md) · [Run L scores](../results/full-l/score.txt) · [GPU samples](../results/full-l/fullrun.jsonl)

The supplied 14 ms weight-read and 12 ms KV-read estimates are bandwidth models. The KV estimate depends on live context lengths. Effective bandwidth, dequantization, arithmetic, the unquantized language-model head, attention, sampling and CPU gaps all affect elapsed time. The earlier 63% and 5% attention profiles measured prefill-heavy work on **one** card. They do not partition loaded TP2 decode. If one attributed the full 25 ms difference between 51 and 14 + 12 to the layer reductions, each would need to cost **347 µs** on average. Look for this in a trace. [Probe and profile descriptions](../README.md) · [Pinned checkpoint config](https://huggingface.co/JunHowie/Qwen3-8B-GPTQ-Int8/raw/e131f54dea2ba1f99bbee218f75548ed00646cb9/config.json)

## The TP path and its latency

- **High confidence.** Each of the 36 layers reduces the attention output projection and the MLP down projection. Q, K and V share a column-parallel projection. Gate and up share another. For 1, 16, 32 and 64 actual FP16 rows of width 4,096, the payload per layer reduction is 8, 128, 256 and 512 KiB. Padded graph rows, prefill and verification can change the payload. Count **72 layer reductions per rank**. The vocabulary-sharded embedding normally performs another reduction, and logits collection can add much larger transfers. At batch 32, even half of a 151,936-entry FP16 vocabulary is about 4.6 MiB across the batch. Inspect the sampling path and its actual dtype. [Qwen3 projections](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L95-L123) · [Shared Qwen MLP](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py#L80-L115) · [Row-parallel reduction](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/linear.py#L1844-L1854) · [Embedding reduction](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/vocab_parallel_embedding.py#L554-L569) · [Logits gather](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/logits_processor.py#L122-L135)
- **High confidence.** Run L logged only `PYNCCL` for group `tp:0`. vLLM dispatches to `PyNcclCommunicator.all_reduce`, allocates a separate output and calls `ncclAllReduce` on the current CUDA stream. This path participates in CUDA graph capture. Run L captured both FULL and PIECEWISE graphs. A replayable decode shape can therefore run all 72 reductions without 72 Python calls at replay time. The reductions still move data and synchronize ranks. The startup log cannot establish a graph hit for a particular request. Use `--cudagraph-metrics` and a trace. [Run L capture](../results/full-l/engine.log#L375) · [vLLM dispatch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/cuda_communicator.py#L454-L471) · [PyNCCL](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/pynccl.py#L273-L304) · [Capture context](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/parallel_state.py#L1699-L1733)
- **High confidence in the rule, medium-high for this host.** NCCL tries P2P, SHM, then NET. SHM requires a common host and SHM device, enabled SHM and a topology decision that permits it. The GPU kernel can read or write mapped shared host buffers through PCIe. This does not require a CPU thread to memcpy each token. A cuMem host allocation and a legacy `/dev/shm` segment can both back SHM. NET can carry data if SHM is ineligible or network transport is preferred. A socket bootstrap message, or vLLM's shared-memory worker queue, establishes neither data path. Read the NCCL **channel** lines. [Transport selection](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/transport.cc#L15-L39) · [SHM checks and mappings](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/transport/shm.cc#L60-L82) · [NCCL host allocation](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/troubleshooting/runtime_and_mpi_issues.html)

| External out-of-place SUM benchmark | 8 KiB | 256 KiB | What transfers to this test |
|---|---:|---:|---|
| 2 × Tesla T4, NCCL 2.8.3, P2P disabled, SHM confirmed | 13.63 µs | 56.63 µs | Same GPU type. FP32 data, one process, older NCCL and a different host. [Original output](https://github.com/NVIDIA/nccl/issues/428#issuecomment-739106453) |
| 2 × RTX 4090, PCIe 4.0, P2P disabled | 8.32 µs | 37.49 µs | Independent scale check. Different GPU and PCIe generation, FP32, one process. [Original output](https://github.com/NVIDIA/nccl-tests/issues/117) |

For planning on Kaggle, start near **15 µs and 60 µs**, respectively. Allow a several-fold miss on either size, especially with rank skew, NUMA placement or slow PCIe links. These are estimates for warmed transfers. Each 10 µs saved per call saves at most 0.72 ms across the 72 dependent layer calls. A 20% improvement on the T4 reference at 256 KiB would save about **0.82 ms**, or **1.6%** of 51 ms, if it all lies on the critical path. An early rank can spend extra time in an NCCL kernel waiting for its peer. Compare traces on both ranks before attributing that time to PCIe.

## Notebook checks

Run these in the same Kaggle session, with the serving overlay installed. Use the same visible devices and environment as the engine. The code references were checked against the extracted vLLM 0.34.0 wheel (commit 62d4bc3c7), the FlashInfer 0.7.3 wheel and NCCL tag v2.30.7-1. The transfer test can run before the engine occupies the cards.

```bash
nvidia-smi topo -m
nvidia-smi topo -p2p p
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,clocks.sm,power.draw --format=csv
df -h /dev/shm
env | grep -E '^(CUDA_VISIBLE_DEVICES|NCCL_(P2P_DISABLE|P2P_LEVEL|SHM_DISABLE|PROTO|ALGO|CUMEM_HOST_ENABLE)|VLLM_SKIP_P2P_CHECK)=' || true
VLLM_CACHE_ROOT="$(mktemp -d)" python - <<'PY'
import torch
from vllm.distributed.device_communicators.all_reduce_utils import gpu_p2p_access_check
print("torch-linked NCCL", torch.cuda.nccl.version())
for src, dst in ((0, 1), (1, 0)):
    print(src, dst, "driver", torch.cuda.can_device_access_peer(src, dst),
          "IPC transfer", gpu_p2p_access_check(src, dst))
PY
```

The driver call corresponds to `cudaDeviceCanAccessPeer`. The second check runs transfers across processes and uses a fresh cache. vLLM 0.34 defaults `VLLM_SKIP_P2P_CHECK=1` to trusting the driver. `0` selects the transfer check during initialization. Neither setting grants peer access. Topology names such as PIX, PHB and SYS describe distance. They do not certify peer access. Also sample PCIe state under load because idle link speeds can be lower. If results conflict, NVIDIA's `simpleP2P` checks peer reads and validates data. A host or VM configuration can block peer access. There is no notebook flag that can grant a capability the provider has withheld. [vLLM driver check](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/custom_all_reduce.py#L86-L100) · [IPC transfer and cache](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/all_reduce_utils.py#L346-L426) · [NVIDIA GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

For one diagnostic engine start, record transport by rank. Run the normal probe after readiness to establish lazy connections. Compare TP group ranks, PIDs and byte sizes. Disable diagnostic logging for timed A/B runs.

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,SHM,NET,P2P,TUNING \
NCCL_DEBUG_FILE='/kaggle/working/nccl.%h.%p.log' python serve.py
grep -Eh 'Channel .*via |AllReduce: .*Bytes|CUMEM|MMAP' /kaggle/working/nccl.*.log | head -120
```

Look for `via SHM/direct`, `via P2P/...` or `via NET/...`. TUNING reports the algorithm, protocol and channel range per size. `NCCL_SHM_DISABLE=1 NCCL_P2P_DISABLE=1` is an optional **diagnostic** control on the microbenchmark. Confirm a NET channel line before comparing its cost. [NCCL tuning log](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/enqueue.cc#L819-L826)

For a matching latency measurement, use the two-worker PyNCCL test below in a notebook shell cell. It uses the installed library, FP16 SUM and separate input and output buffers. Each replay contains 72 serial collectives of the same size. The test checks the result on both ranks and reports the slower rank's mean per call in each trial. p50 and p95 refer to **trial means**. This isolates communication and amortizes launch time. The full engine interleaves compute, uses many buffers and runs under CPU load.

```bash
cat > /tmp/tp_ar_probe.py <<'PY'
import os
import statistics
import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
comm = PyNcclCommunicator(dist.group.WORLD, rank)
assert not comm.disabled
stream = torch.cuda.Stream()
for rows in (1, 16, 32, 64):
    x = torch.full((rows, 4096), rank + 1., dtype=torch.float16, device=f"cuda:{rank}")
    y = torch.empty_like(x)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            comm.all_reduce(x, y, stream=stream)
    stream.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(72):
            comm.all_reduce(x, y, stream=stream)
    graph.replay()
    torch.cuda.synchronize()
    assert (y == 3.).all().item()
    trial_means = []
    for _ in range(21):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        dist.barrier()
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        us = torch.tensor(start.elapsed_time(end) * 1000 / 720)
        dist.all_reduce(us, op=dist.ReduceOp.MAX)
        trial_means.append(us.item())
    if rank == 0:
        print(rows, "rows, us/call p50,p95:", round(statistics.median(trial_means), 2),
              round(sorted(trial_means)[19], 2), flush=True)
    del graph
dist.barrier()
comm.destroy()
dist.destroy_process_group()
PY
torchrun --standalone --nproc-per-node=2 /tmp/tp_ar_probe.py
```

For an independent cross-check with an MPI build of NVIDIA `nccl-tests`, run `mpirun -np 2 ./build/all_reduce_perf -g 1 -b 8K -e 512K -f 2 -d half -o sum -w 20 -n 72 -G 10 -c 1 -a 3`. Check the NCCL version actually loaded. Read the out-of-place column and require zero errors. Repeat without `-G 10` for ordinary launches. One process with `-g 2` is a weaker comparison. [NVIDIA test build](https://github.com/NVIDIA/nccl-tests) · [Test options](https://github.com/NVIDIA/nccl-tests/blob/master/src/common.cu)

## Which communication settings apply

| Setting | Effect on this pair |
|---|---|
| `NCCL_PROTO=allreduce:LL` or `allreduce:Simple` | Real A/B. LL trades bandwidth for short-message latency. Simple may win on larger payloads. Auto can change protocol by size. Scope the experiment to AllReduce so gather and PP traffic keep their defaults. The queued `NCCL_PROTO=LL` test affects other operations too. |
| `NCCL_PROTO=LL128` | Leave on auto selection. The 2.30.7 automatic test requires a suitable intra-node path. A T4 PCIe SHM link fails the NVLink-class distance check. NVIDIA warns that explicitly enabling LL128 on unsupported paths can corrupt data. [Protocol gate](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/graph/tuning.cc#L518-L537) |
| `NCCL_ALGO=allreduce:Ring` or `allreduce:Tree` | Both use the same two endpoints. Kernel phases and channel choices can still differ. Benchmark both only if auto is costly. NVLS offloads reductions to an NVSwitch on supported newer hardware. T4 PCIe has no such switch. |
| `NCCL_SHM_USE_CUDA_MEMCPY`, `NCCL_SHM_MEMCPY_MODE` | **No effect in tagged 2.30.7.** Neither name occurs in the NCCL source tree. The SHM transport registers `SHM_DISABLE` and `SHM_LOCALITY` and maps host buffers for both GPUs. `NCCL_SHM_LOCALITY=1` allocates data on the sender side, `2` on the receiver side (default). Consider this only if measured NUMA locality is poor. [SHM implementation](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/transport/shm.cc#L53-L82) |
| `NCCL_P2P_LEVEL`, `NCCL_P2P_DISABLE` | The level sets the greatest eligible topology distance. Even `SYS` requires working driver peer access. Disabling P2P is useful for a control if a different VM exposes a peer link. |
| `NCCL_MIN_CTAS`, `NCCL_MAX_CTAS`, `NCCL_NTHREADS` | CTAs bound GPU communication blocks. Legacy `NCCL_MIN_NCHANNELS`/`NCCL_MAX_NCHANNELS` also exist and are deprecated. More blocks can help bandwidth or waste work on small messages. `NTHREADS` sets CUDA threads per block, with choices 64, 128, 256 and 512. It does not set CPU thread count. [NCCL thread selection](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/graph/tuning.cc#L245-L256) |
| `NCCL_BUFFSIZE` | Default 4 MiB for Simple. It sizes the transport buffer. LL has separate buffers. Shrinking Simple can change chunking for larger operations and affect prefill. Low priority for 8–256 KiB. [Buffer parameters](https://github.com/NVIDIA/nccl/blob/v2.30.7-1/src/init.cc#L814-L816) |
| `NCCL_CUMEM_ENABLE`, `NCCL_CUMEM_HOST_ENABLE` | Device and host allocation controls. `NCCL_CUMEM_HOST_ENABLE=0` can diagnose container allocation or NUMA failures by using legacy SHM. Both allocations still stage through host memory. |
| `NCCL_GRAPH_REGISTER`, `NCCL_GRAPH_MIXING_SUPPORT`, `NCCL_GRAPH_STREAM_ORDERING` | Registration has documented CollNet/P2P prerequisites. Mixing and stream ordering control support for outstanding graph and eager calls. Changing them can break valid launch orders. Graph capture is already active. Leave these at their defaults for serving. |

NCCL documents its function-specific syntax, environmental defaults and graph restrictions in the version used by run L. [NCCL 2.30.7 environment reference](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/env.html) · [NCCL 2.30.7 tuning guide](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/troubleshooting/performance_and_tuning.html)

**Other all-reduce backends.** vLLM custom all-reduce exits when its P2P check fails. Its buffers use GPU IPC. There is no pinned-host implementation behind that flag. vLLM's torch symmetric-memory backend rejects SM75, and its normal FlashInfer all-reduce rejects world size two in this run. The separate opt-in `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` does accept TP2 and FP16. FlashInfer 0.7.3 builds a shared workspace from device buffers and maps the peers. The name “PCIe” describes a peer-accessible PCIe path. It does not supply host staging on a pair that fails the transfer test. Confidence high. [vLLM custom guard and allocation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/custom_all_reduce.py#L268-L301) · [Symmetric-memory gate](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/symm_mem.py#L57-L82) · [Separate IPC backend](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py#L30-L89) · [FlashInfer IPC workspace](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/comm/pcie_ipc_ar.py#L288-L345)

## Can vLLM remove those collectives?

**Pipeline parallelism (PP) can.** With TP1/PP2, each stage runs roughly half the layers, with full-width weights for those layers. Qwen3 supports PP through Qwen2Model. One stage boundary carries hidden states and the residual, about **512 KiB total** for 32 FP16 rows before padding. The last stage sends sampled IDs back. There is also message metadata. The implementation uses nonblocking sends and waits before reusing buffers. A single sequence must pass through both stages in order. Independent batches can overlap. Removing 72 reductions does not predict the net change in latency or throughput. [Model inheritance](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L269-L281) · [Stage outputs](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen2.py#L403-L442) · [Worker send/receive](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py#L1452-L1499) · [Sample feedback](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py#L2235-L2253)

**Async scheduling defaults on here, including with GPU n-grams.** The multiprocessing executor supports it. The config allows `PP size + 1` outstanding batches with async scheduling, or `PP size` without it. PP2 therefore has queue capacity three or two. Filling those slots requires runnable work. The setting does not split a batch of 32 into two equal batches. `--enable-dbo` and `--ubatch-size` use a different mechanism. The GPU runner lists dual batch overlap with PP as unsupported. Check per-stage overlap and per-GPU utilization in S1, S2 and S4. The contest requires each card to average at least 50% in each of those scenarios. One GPU is a diagnostic control only. [Async default](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L1587-L1637) · [MP support](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/executor/multiproc_executor.py#L699-L701) · [Queue depth](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L559-L566) · [DBO restrictions](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L3378-L3406) · Contest specification, p. 1 (organisers’ task brief)

**Dense Qwen3 has no sequence-parallel switch that removes these reductions.** The wheel has no generic `--enable-sequence-parallelism` CLI. Its `--enable-hc-sp` is for HyperConnection in Qwen4Exp. Expert sequence parallelism requires expert layers. The CUDA all-reduce + RMSNorm fusion gate selects SM90 or the SM100 family with FlashInfer. Even there, a fused norm still needs cross-rank data. Decode context parallelism for GQA requires TP greater than the total KV head count. TP2 with eight KV heads fails that check. Confidence high for all three exclusions. [Sequence-parallel options](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/parallel.py#L193-L206) · [Expert path](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/parallel.py#L850-L875) · [Fusion architecture check](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L208-L231) · [DCP validation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/model.py#L1598-L1626)

## Four vCPUs and streaming

**Keep `--stream-interval 1` for submission.** Page 6 requires tokens to be “transmitted as they are generated” and prohibits a single batch at the end. It sets no numerical allowance for deliberate buffering. Intervals 2 and 4 both produce an incremental stream on long answers. The implementation emits the first available output, waits for the chosen token count on later outputs and flushes the remainder on finish. That intentional wait makes contest acceptance uncertain. Interval 2 is the lower-risk diagnostic. Interval 4 is harder to justify. At 51 ms/token, the first held token can wait about 51 ms or 153 ms, and regular chunks can arrive about 102 ms or 204 ms apart. Naturally accepted speculative tokens can already arrive together with interval 1. Confidence high in behavior, moderate in rule interpretation. Contest specification, pp. 4 and 6 (organisers’ task brief) · [Interval gate](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/output_processor.py#L382-L407)

| Setting or component | What changes on the four-vCPU machine |
|---|---|
| SSE processing | The load generator awaits and parses each SSE line. It times the first and last **nonempty content** and divides by the reported completion token count minus one. An interval can reduce API serialization, writes, router wakeups and client JSON parsing. The API still receives engine output and updates the detokenizer before the interval gate. A passing score alone cannot establish compliance. The single-backend router forwards available bytes, inspects content until the first relevant delta, and disables its access log. [Load generator](../kit/loadgen.py#L111) · [Router stream](../router/router.py#L340) · [vLLM output processing](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/output_processor.py#L818-L856) |
| `--api-server-count` and uvloop | One frontend is the DP1 default. Count zero starts headless mode and removes the required HTTP service. Extra API processes consume CPU and memory. Test two only if one API process saturates a core and the cgroup has spare CPU. The vLLM single frontend already uses `uvloop.run`. The aiohttp router starts via `web.run_app` and the kit uses asyncio. Keep the official load generator intact. [Frontend defaults and dispatch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/cli/serve.py#L107-L156) · [Router entry point](../router/router.py#L450) |
| Stats and logs | `--disable-log-stats` avoids some per-request and per-output statistics work. Run this comparison after collecting baseline metrics with stats enabled. `VLLM_LOG_STATS_INTERVAL=60` reduces summary frequency from 10 s but keeps collection. `--disable-uvicorn-access-log` saves per-request logging. Request-body logging already defaults off. Diagnostic iteration logging is much more intrusive. [Stats collection](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/async_llm.py#L891-L925) · [Stats interval](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/envs.py#L923-L928) · [Access log](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/launchers/api_server/entry.py#L145-L152) |
| Tokenization and detokenization | Keep the fast HF tokenizer and text output. The incremental decoder uses native `DecodeStream` when eligible. Skipping tokenizer initialization or detokenization breaks the normal chat/text path. `VLLM_USE_FASTOKENS=1` requires `fastokens>=0.3.5` and replaces the tokenizer and decoder process-wide. Test only after a tokenizer profile, including identical prompt IDs, Unicode output and public quality. [Incremental decoder](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/detokenizer.py#L27-L66) · [Optional fastokens backend](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/tokenizers/fastokens.py#L5-L39) |
| Worker and CPU threads | Run L already reduced Torch to one thread in the worker and core. `OMP_NUM_THREADS=1` makes that choice explicit. Try `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` or `TOKENIZERS_PARALLELISM=false` only if thread samples show excess runnable pool threads. Less parallel tokenization can hurt TTFT. Busy polling in shared-memory process queues can use CPU while waiting for GPU work. More threads, or the optional `VLLM_USE_SPINLOOP_EXT=1`, do not prove more useful work. [Run L thread log](../results/full-l/engine.log#L355) · [Queue spin and idle behavior](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/shm_broadcast.py#L123-L145) |
| `--max-num-seqs`, output chunk size | The first caps running requests and sizes resources. A cap of 64 still admits the contest peak and can reduce initialization/capture allocations. A cap of 16 or 32 can raise queue delay in S4. At a fixed active batch, a smaller cap does little to reduce per-token work. `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=128` already processes an ordinary 16–64-request engine output in one slice. Changing it trades event-loop fairness for yields. It does not control SSE token buffering. [Scheduler cap](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L128-L141) · [Output handler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/async_llm.py#L888-L906) |

### Measure CPU and GPU time on the same interval

From the attached tools directory, record a warmed, short-prompt run at fixed concurrency. Keep the SJF router and official kit for score comparisons. The example below captures 60 one-second samples. On a cgroup-v2 host, use the workload's actual cgroup path from `/proc/self/cgroup` if the container exposes a hierarchy above it.

```bash
ps -e -o pid,ppid,comm,args --sort=pid > /kaggle/working/processes.txt
cat /proc/self/cgroup /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpuset.cpus.effective
cat /sys/fs/cgroup/cpu.stat > /kaggle/working/cpu.before
pidstat -u -w -p ALL 1 60 > /kaggle/working/pidstat.txt &
cpu_monitor=$!
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw --format=csv -l 1 > /kaggle/working/gpu-step.csv &
gpu_monitor=$!
python bench.py --mode conc --clients 32 --plen 300 --out 300 --secs 60
wait "$cpu_monitor"
kill "$gpu_monitor"
cat /sys/fs/cgroup/cpu.stat > /kaggle/working/cpu.after
```

If `pidstat` is absent, substitute `top -b -d 1 -n 61 -w 200` and discard its first sample. Use `pidstat -t -u -w -p PID 1 10` for an individual hot process. Capture the load generator as well as the router, API, engine core and both workers. On the usual process scale 100% is one logical CPU. Compare summed CPU seconds per output token, one-core saturation, involuntary switches, and deltas of `nr_throttled` and `throttled_usec`. Where available, also read the cgroup's `cpu.pressure`. High GPU utilization includes NCCL activity. A busy worker can be waiting for a peer. Strong evidence of a host limit is a busy critical process or quota stalls **plus** GPU gaps that shrink after a CPU-only change at the same batch and context length.

For a short shape log, add `--engine-args='--enable-logging-iteration-details --cudagraph-metrics'`. Keep stats enabled. Filter to `0 context tokens` and the same number of generation requests. In queued async mode “iteration elapsed time” times the wait for an already-submitted future. It does not time the entire GPU step. For device attribution use a second, short trace. Start the launcher as below, start the concurrent probe, then issue the two HTTP calls in a second notebook shell while it decodes. Keep profilers and per-iteration logs off in score runs. [Iteration log fields](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py#L185-L215) · [Async wait timer](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py#L827-L846) · [Profiler and HTTP routes](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/serve/profile/api_router.py#L38-L68)

```bash
python serve.py --engine-args='--profiler-config.profiler torch --profiler-config.torch_profiler_dir /kaggle/working/trace --profiler-config.torch_profiler_with_stack false --profiler-config.ignore_frontend true'
# During steady decode
curl -fsS -X POST -H 'Content-Type: application/json' -d '{"max_iterations":20}' http://127.0.0.1:8001/start_profile
sleep 3
curl -fsS -X POST http://127.0.0.1:8001/stop_profile
```

Read each worker trace separately. Measure time between consecutive decode forwards, GPU idle gaps, and time in NCCL, Marlin, attention, vocab projection, logits collection and sampling. Match graph replays to the shape log or a fixed workload. Do not sum both ranks' elapsed times. Compare a direct-to-8001 synthetic run against the same run through port 8000 to isolate the router at short prompts. Direct access bypasses admission, so use the routed endpoint for the contest tests.

## Other decode controls on SM75

- **Marlin.** The 8B log selected `MarlinLinearKernel`. It supports SM75. `VLLM_MARLIN_USE_ATOMIC_ADD=1` is read, but the dense GPTQ wrapper rejects a padded local output dimension `N >= 2048` or `K < 2048`. On TP2 this checkpoint's fused QKV has N=3072, output projection 4096, fused gate/up 12288 and down projection 4096. All four fail the N test. `VLLM_MARLIN_INPUT_DTYPE` is a removed variable and raises a config error. This release has no exposed Marlin tile-size CLI for these dense GEMMs. Fused MoE tuners do not run on Qwen3-8B. Confidence high. [Marlin dispatch](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/kernels/linear/mixed_precision/marlin.py#L163-L181) · [Atomic-add test](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/utils/marlin_utils.py#L669-L716) · [Removed variable](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/envs.py#L652-L661)
- **FlashInfer decode.** Run L resolved `flashinfer-native`, FP16 queries and FP16 KV on SM75. TP2 has 16 query and four KV heads per GPU. vLLM explicitly chooses native `fa2` below SM90 and passes `use_tensor_cores=True` to the decode wrapper. There is no gain from “enabling” that option. A low-priority kernel microbenchmark could compare FlashInfer's `backend="fa2", use_tensor_cores=True` with `backend="auto", use_tensor_cores=False` for *single-token* queries, FP16, 16/4 heads, head dimension 128, matched pages and context lengths. Validate both against a reference. The server also supports multi-token speculative queries, so flipping the boolean globally is a different and riskier test. [vLLM backend choice](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L120-L122) · [Wrapper setup](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/flashinfer.py#L1505-L1525) · [FlashInfer decode](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/decode.py#L1695-L1757)
- **CUDA graph sizes.** Run L already captured 16, 32 and 64-request buckets and used 2.44 GiB for graphs. Smaller grids can help readiness and KV capacity, while wider gaps add padded rows. The CLI is `--cudagraph-capture-sizes`, not `--cuda-graph-sizes`. On model runner V2 prefer `--compilation-config.decode_cudagraph_capture_request_sizes` or `--compilation-config.max_decode_cudagraph_capture_requests`. Prefill has a separate token-count grid. Measure padding and hit rate before adding captures. [Run L resolved sizes](../results/full-l/engine.log#L20) · [Capture memory](../results/full-l/engine.log#L377) · [Capture-size units](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/compilation.py#L751-L805)
- **Other passes.** Qwen3 applies RMSNorm to Q and K, then rotary embeddings. The optional Q/K norm + RoPE fusion matches FP16 and head dimension 128. It is off in run L. This is a local compute optimization separate from the unsupported all-reduce fusion. The pass logs how many sites matched. The upstream CUDA dispatcher selects the base kernel on SM75. A positive match count and an on-device timing are still needed. The model also implements `compute_logits_local` for batch-sharded sampling. That option trades the usual vocabulary gather for an all-to-all of logits and a gather of sampling results. It leaves the 72 layer calls intact. [Qwen3 forward](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L156-L173) · [Fusion gates and match count](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py#L208-L269) · [CUDA kernel selection](https://github.com/vllm-project/vllm/blob/v0.34.0/csrc/fused_qknorm_rope_kernel.cu#L833-L844) · [Local logits](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py#L339-L350) · [Batch-sharded transfer](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/sample/batch_shard.py#L386-L413)

## Ranked experiments

Run each candidate against a warm control on the same VM. Repeat the control at the end. Record startup time, active batch, context lengths, GPU clocks, TPOT p50/p95, output tokens/s and routed S1/S4 good/min. For a finalist, repeat all four scenarios, both-card utilization and public quality. G/H/K/L with the same serving policy already span +130.0 to +135.1. Treat the gains below as conditional estimates. The commands assume the tools dataset directory used by `serve.py`. [Reference results](../README.md) · [Queued comparison](../kaggle/tools/variants_a.json)

| Rank | Exact change | Expected gain | Risk and verification |
|---|---|---|---|
| 1 | Start with `python serve.py` and the diagnostic commands above. On free cards compare `torchrun --standalone --nproc-per-node=2 /tmp/tp_ar_probe.py` against `NCCL_PROTO=allreduce:LL` and then `NCCL_PROTO=allreduce:Simple` prefixed to the same command. Apply the winner with e.g. `NCCL_PROTO=allreduce:LL python serve.py`. | Measurement alone gives zero. At the published T4 rate, 10–30% faster layer reductions would save roughly 0.4–1.2 ms per loaded step. Auto can win. | Different sizes prefer different protocols. Verify channel transport, selected protocol, identical sums and the full engine under load. Unset debug logging during timing. |
| 2 | Compare `python serve.py --no-spec` with `python serve.py --no-spec --engine-args='--tensor-parallel-size 1 --pipeline-parallel-size 2 --distributed-executor-backend mp --async-scheduling'`. Use `CUDA_VISIBLE_DEVICES=0 python serve.py --no-spec --engine-args='--tensor-parallel-size 1'` as a fit/latency control. | PP removes all 72 layer calls. About 4 ms of gross savings at the external batch-32 rate, before stage costs. Net throughput can rise or fall. Expect worse single-user latency if serial weight reads dominate. | The queued TP2 run enables batch-one speculation while PP2 and one GPU disable it. Add the matched TP2 control for S3 and check resolved token budgets for all variants. Compare stage overlap and GPU utilization. A one-GPU run cannot qualify for S1/S2/S4. Only compare two-replica throughput using both instances under concurrent load. |
| 3 | For CPU contention, try `python serve.py --engine-args='--disable-log-stats --disable-uvicorn-access-log'`. For a lighter logging-only change try `VLLM_LOG_STATS_INTERVAL=60 python serve.py --engine-args='--disable-uvicorn-access-log'`. | Likely small. Expect reduced CPU per token before any material GPU time change. | Less observability. Use the kit and external CPU samples to compare CPU seconds/token, TTFT and goodput. If the API alone saturates a core and quota is spare, run the independent `--engine-args='--api-server-count 2'` test. Extra processes can worsen contention. |
| 4 | If logits transfer or sampling is material in the trace, run `python serve.py --engine-args='--enable-batch-sharded-sampling'`. | Possible savings outside the 72 layer reductions. Upper bound is the measured logits/sampler share. Small batches may slow down. | All-to-all and result gathering also use PCIe. Check sampling kernels/transfer bytes, public accuracy and both S1 and S3 with the original n-grams. |
| 5 | Try `python serve.py --engine-args='--max-num-seqs 64'`. Separately try `python serve.py --engine-args='--compilation-config.max_decode_cudagraph_capture_requests 64'`. | Most likely shorter capture and more KV headroom. Expect little change at an exact 32-row capture unless padding or preemption falls. | Compare logged graph sizes, graph hit rate, padding, KV capacity, S2 completion count and S4 queue delay. Keep the 8,192-token context. |
| 6 | If a trace shows time in Q/K normalization and RoPE, run `python serve.py --engine-args='--compilation-config.pass_config.enable_qk_norm_rope_fusion true'`. | At most the measured time in the affected kernels. Zero if no pattern matches. | Compile or kernel failure, cold startup, or numerical drift. Check `Fused QK Norm+RoPE on ... sites` with debug logging in one diagnostic start, then compare kernels, readiness and quality. |
| 7 | Only if the layer reductions remain large, prefix the PyNCCL probe with `NCCL_ALGO=allreduce:Ring` and separately `NCCL_ALGO=allreduce:Tree`. Then try **one change at a time** from `NCCL_MAX_CTAS=2`, `NCCL_MIN_CTAS=2`, `NCCL_NTHREADS=128` and `NCCL_BUFFSIZE=1048576` (last with Simple). | Small or zero after protocol selection. Translate µs saved using 0.072 ms per µs across the 72 calls. | More channels can waste SM time. Fewer can hurt prefill and large logits messages. Read TUNING logs to confirm a changed launch. Retest at 8–512 KiB and under mixed S1/S2 load. |
| 8 | For a **streaming diagnostic**, compare `python serve.py --engine-args='--stream-interval 1'` with `--engine-args='--stream-interval 2'` and `--engine-args='--stream-interval 4'` in separate runs. | Up to roughly half or three quarters fewer steady one-token content events. CPU and score gains may be zero. | Record first nonempty content, time between chunks, final usage, output text and CPU seconds/token. Rule acceptance for deliberate buffering is unresolved. Use interval 1 for submission without organizer clarification. |
