# Prepare and test mixed 4-bit and 8-bit Qwen3-8B

This experimental checkpoint uses the original Qwen3-8B weights at revision `b968826d9c46dd6066d109eabc6255188de91218`. The existing contest preset uses GPTQ INT8. Build the candidate offline and check quality before a T4 speed test. [Preparation script](prepare.py) · [Original weights and licence](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) · [Research and selection criteria](../notes/research_int4.md)

## Build on one RTX 5090

Use Linux x86-64, Python 3.11, a 32 GB RTX 5090 and an NVIDIA driver that supports CUDA 13.0. The build uses the CUDA 12.8 PyTorch wheel. The separate serving environment uses CUDA 13.0. Plan for 64 GB of host RAM and about 90 GB of free disk for the two environments, downloads and exported weights. These are planning estimates. A recent driver such as 580.126.20 or later covers both wheel families. [NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-toolkit-release-notes/index.html) · [LLM Compressor release metadata](https://pypi.org/pypi/llmcompressor/0.10.0/json) · [vLLM release metadata](https://pypi.org/pypi/vllm/0.34.0/json)

Run from the repository root. Use fresh environment and output paths. The Python 3.11 dependency resolver accepted the package sets below. GPU execution remains untested.

```bash
python3.11 -m venv .venv-quant
source .venv-quant/bin/activate
python -m pip install --index-url https://pypi.org/simple \
  llmcompressor==0.10.0 compressed-tensors==0.14.0 torch==2.9.1 \
  transformers==4.57.6 datasets==4.6.0 accelerate==1.12.0 \
  auto-round==0.10.2 huggingface-hub==0.36.2 safetensors==0.8.0
python -m pip check
CUDA_VISIBLE_DEVICES=0 python quant/prepare.py --out artifacts/qwen3-8b-mixed
deactivate
```

The script applies GPTQ once to the original weights. It keeps groups of 128 input channels and uses symmetric integers. It uses static weight ordering and FP16 scales. It applies squared-error clipping to the 4-bit groups and min/max scales to the 8-bit groups. The 4-bit weights are the MLP gate and up projections in 30 blocks. Blocks 0, 1, 6, 16, 34 and 35 keep all projections at 8 bits. All attention and MLP down projections use 8 bits. Embeddings, the untied output head and activations use FP16.

Calibration uses 256 UltraChat training conversations and 256 blocks of English WikiText-103 training paragraphs. Each sample has at most 1,024 tokens. The script pins both dataset revisions and prints the token count and a hash of the actual calibration input. It processes one decoder block at a time and holds intermediate batches in host memory. Budget **1–4 hours** for preparation after download, with low confidence until the first run. Use the per-block progress times to refine that estimate. The exporter checks all 252 packed projections and their scales, both dense vocabulary matrices, and the saved non-thinking chat template before publishing the output directory. [UltraChat training split](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) · [WikiText training split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

## Compare against FP16 on the same 5090

```bash
python3.11 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install --index-url https://pypi.org/simple \
  vllm==0.34.0 torch==2.14.0 compressed-tensors==0.17.0 transformers==5.22.2 \
  aiohttp==3.14.5 huggingface-hub==2.5.0 pyarrow==22.0.0
python -m pip check
CUDA_VISIBLE_DEVICES=0 bash quant/eval.sh artifacts/qwen3-8b-mixed results/quant-mixed-5090
```

The script serves one model at a time on loopback port 8073. Set `PORT` to use another free port. Both servers use TP1, FP16, eager execution, the same generation defaults, no speculation and 32 client slots. The mixed server requests Marlin and the script checks the dispatch log. The client runs the original kit with greedy decoding, thinking off and normal EOS. It tests the public 300 questions and two hidden-mode draws of 1,000 questions each, using seeds 17 and 43. Each draw has 400 GSM8K, 300 CRUXEval and 300 TriviaQA items. The two draws can overlap. The organisers choose the final seed. Allow roughly 30–120 minutes for the six tests after download, subject to actual output length and token throughput. [Evaluation script](eval.sh) · [Kit selection and scoring](../kit/quality.py)

The results directory contains two engine logs, six kit JSON files and `comparison.txt`. The comparison gives net accuracy change, gains and losses by source and an approximate stratified paired 95% interval for each draw. It returns 2 if the public loss exceeds 3 percentage points or either hidden-mode loss exceeds 1.5 points. An HTTP failure invalidates the comparison. The public baseline on the 5090 can differ from 75.33% on T4.

If the candidate meets those targets, test its packed weights on the Kaggle pair with the contest runtime. Use the project's normal tokenizer files, including any exported `*.jinja`, and the candidate's own config and shards. Smoke-test the two ranks with `--tensor-parallel-size 2 --dtype half --linear-backend marlin`. Check `Using MarlinLinearKernel for CompressedTensorsWNA16`, then compare quality, S1 and S3 against the INT8 preset in the same session. Require a repeatable speed improvement before selecting it. If selected, include the preparation script and prepared weights in the contest hand-in and make the Kaggle Dataset available to the organisers.
