import os, sys, time, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
model, mnbt, attn, prof = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
kw = dict(model=model, dtype="half", max_model_len=8192, gpu_memory_utilization=0.90, max_num_batched_tokens=mnbt,
          enforce_eager=prof, enable_prefix_caching=False)
if attn != "default":
    kw["attention_config"] = {"backend": attn}
llm = LLM(**kw)
chk = llm.generate(["The three most important causes of the French Revolution were"], SamplingParams(max_tokens=48, temperature=0))
print("CHECK_TEXT", json.dumps({"attn": attn, "text": chk[0].outputs[0].text}), flush=True)
import random
rng = random.Random(0)
tok = llm.get_tokenizer()
def prompts(n, L):
    return [{"prompt_token_ids": [rng.randrange(1000, 30000) for _ in range(L)]} for _ in range(n)]
sp = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True)
llm.generate(prompts(2, 3500), sp)  # warmup
N = 12
t = time.time(); llm.generate(prompts(N, 3500), sp); dt = time.time() - t
print("PREFILL_TOK_S", json.dumps({"model": model, "mnbt": mnbt, "attn": attn, "tok_s": round(N * 3500 / dt, 1), "secs": round(dt, 2)}))
# decode speed at batch 32 with 1500-token context
spd = SamplingParams(max_tokens=128, temperature=0, ignore_eos=True)
t = time.time(); o = llm.generate(prompts(32, 1500), spd); dt = time.time() - t
print("BATCH32_E2E", json.dumps({"secs": round(dt, 2), "out_tok_s": round(32 * 128 / dt, 1)}))
if prof:
    import torch
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        llm.generate(prompts(4, 3500), sp)
    print("PROFILE_PREFILL\n" + p.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        llm.generate(prompts(32, 1500), SamplingParams(max_tokens=16, temperature=0, ignore_eos=True))
    print("PROFILE_MIXED\n" + p.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
