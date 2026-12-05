"""Quality check: math, code and facts with checkable answers, temperature=0, thinking off, normal stop at EOS.

    python quality.py --url http://localhost:8000 --out quality.json

Public set (in this package): 100 GSM8K math problems, 100 CRUXEval code-output questions, 100 TriviaQA facts.
The hidden final set has 1000 other tasks from the same three sources; the rule is the same:
accuracy may be at most 3 percentage points below the baseline.
"""
import argparse, ast, asyncio, json, os, random, re, string
import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "contest.json")))
Q = CFG["quality"]


def last_answer(t):
    m = re.findall(r"Answer:\s*(.+)", t)
    return (m[-1] if m else t).strip()


# ---------------------------------------------------------------- math: GSM8K
def math_items():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    d = Q["data"]["gsm8k"]
    rows = pq.read_table(hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])).to_pylist()
    return [{"kind": "math", "prompt": r["question"] + "\n\nSolve step by step, then finish with a line 'Answer: <number>'.",
             "gold": float(r["answer"].split("####")[-1].strip().replace(",", "")), "max_tokens": 600} for r in rows]


def math_ok(text, gold):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text) or re.findall(r"(-?[\d,]*\.?\d+)", text)
    try:
        return bool(m) and abs(float(m[-1].replace(",", "")) - gold) < 1e-6
    except ValueError:
        return False


# ---------------------------------------------------------------- code: CRUXEval output prediction
def code_items():
    from huggingface_hub import hf_hub_download
    d = Q["data"]["cruxeval"]
    rows = [json.loads(l) for l in open(hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"]))]
    return [{"kind": "code", "gold": r["output"], "max_tokens": 400,
             "prompt": "What does this Python call return?\n\n```python\n" + r["code"] + f"\n\nf({r['input']})\n```\n\n"
                       "Think briefly if you need to, then finish with a line 'Answer: <Python literal>'."} for r in rows]


def code_ok(text, gold):
    a = last_answer(text).strip().strip("`").strip()
    if a.startswith("python"):
        a = a[6:].strip()
    try:
        return ast.literal_eval(a) == ast.literal_eval(gold)
    except Exception:
        return " ".join(a.split()) == " ".join(gold.split())


# ---------------------------------------------------------------- facts: TriviaQA (no context)
def facts_items():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    d = Q["data"]["triviaqa"]
    rows = pq.read_table(hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"]),
                         columns=["question", "answer"]).to_pylist()
    return [{"kind": "facts", "gold": r["answer"]["normalized_aliases"], "max_tokens": 64,
             "prompt": "Answer the question with just a name, number or short phrase.\n\nQuestion: " + r["question"]
                       + "\n\nReply with a single line 'Answer: <answer>'."} for r in rows]


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def facts_ok(text, gold):
    a = norm(last_answer(text))
    if not a:
        return False
    if a in gold:
        return True
    # a correct alias inside a short answer ("Paris, France") also counts
    return len(a.split()) <= 8 and any(g and re.search(r"\b" + re.escape(g) + r"\b", a) for g in gold)


SOURCES = {"gsm8k": (math_items, math_ok), "cruxeval": (code_items, code_ok), "triviaqa": (facts_items, facts_ok)}


def select(split, counts, seed):
    """Public items are the first ones after a fixed shuffle; a hidden set is drawn from the rest with its own seed."""
    out = []
    for name, (load, _) in SOURCES.items():
        items = load()
        random.Random(0).shuffle(items)
        n_pub = Q["public"][name]
        if split == "public":
            pick = items[:n_pub]
        else:
            rest = items[n_pub:]
            random.Random(seed).shuffle(rest)
            pick = rest[: counts[name]]
        for it in pick:
            it["source"] = name
        out += pick
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default=CFG["served_model_name"])
    ap.add_argument("--conc", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="public", choices=["public", "hidden"])
    ap.add_argument("--seed", type=int, default=0, help="hidden split only")
    ap.add_argument("--counts", default="400,300,300", help="hidden split only: gsm8k,cruxeval,triviaqa")
    a = ap.parse_args()
    counts = dict(zip(SOURCES, map(int, a.counts.split(","))))
    items = select(a.split, counts, a.seed)
    sem = asyncio.Semaphore(a.conc)
    res = [None] * len(items)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as s:
        async def one(i, it):
            body = {"model": a.model, "temperature": 0, "max_tokens": it["max_tokens"],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": it["prompt"]}]}
            async with sem:
                try:
                    async with s.post(a.url + "/v1/chat/completions", json=body) as r:
                        j = await r.json()
                        txt = j["choices"][0]["message"]["content"] or ""
                except Exception as e:
                    txt = "ERR " + repr(e)
            ok = SOURCES[it["source"]][1](txt, it["gold"])
            res[i] = {"source": it["source"], "ok": bool(ok), "tail": txt[-200:]}
        await asyncio.gather(*[one(i, it) for i, it in enumerate(items)])
    acc = sum(r["ok"] for r in res) / len(res)
    by = {}
    for r in res:
        by.setdefault(r["source"], []).append(r["ok"])
    per = {k: sum(v) / len(v) for k, v in by.items()}
    print(json.dumps({"quality_acc": acc, "n": len(res), "by_source": per}), flush=True)
    json.dump({"acc": acc, "n": len(res), "split": a.split, "by_source": per, "items": res}, open(a.out, "w"))


if __name__ == "__main__":
    asyncio.run(main())
