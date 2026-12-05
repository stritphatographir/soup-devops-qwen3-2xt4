"""Micro-benchmark for one OpenAI-compatible endpoint (streaming chat), loadgen-compatible metrics.

  python bench.py --url http://localhost:8001 --mode single --n 3 --out 512
  python bench.py --url http://localhost:8001 --mode conc --clients 32 --plen 1500 --out 250 --secs 60
  python bench.py --url http://localhost:8001 --mode burst --clients 64 --plen 3500 --out 50

Prints one JSON line with TTFT/TPOT percentiles, req/min and out tok/s.
"""
import argparse, asyncio, json, random, statistics as st, time
import aiohttp

WORDS = ("the of and to in is was for on that with as by at from his her an be this which or are have "
         "heating water boiler pressure valve customer service report government budget program agency").split()


def prompt(rng, n_tok):
    # ~1.3 tokens per word for this vocabulary; good enough for load shaping
    return " ".join(rng.choice(WORDS) for _ in range(int(n_tok / 1.3)))


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def one(s, a, text, mt, sysp=None):
    msgs = ([{"role": "system", "content": sysp}] if sysp else []) + [{"role": "user", "content": text}]
    body = {"model": a.model, "messages": msgs, "max_tokens": mt, "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter(); first = last = None; usage = None; status = "ok"
    try:
        async with s.post(a.url + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                return {"status": f"http{r.status}", "err": (await r.text())[:200]}
            async for raw in r.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                j = json.loads(d)
                if j.get("usage"):
                    usage = j["usage"].get("completion_tokens")
                for c in j.get("choices") or []:
                    if (c.get("delta") or {}).get("content"):
                        now = time.perf_counter(); first = first or now; last = now
    except Exception as e:
        return {"status": "error", "err": repr(e)[:200]}
    if usage is None:
        status = "no_usage"
    elif usage < mt:
        status = "short"
    return {"status": status, "ttft": first and first - t0, "e2e": time.perf_counter() - t0, "usage": usage,
            "tpot": (last - first) / (usage - 1) if first and usage and usage > 1 else None}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--mode", choices=["single", "conc", "burst"], default="single")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--clients", type=int, default=32)
    ap.add_argument("--plen", type=int, default=300)
    ap.add_argument("--out", type=int, default=512)
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--sys", type=int, default=0, help="shared system prompt length in tokens (prefix cache)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rng = random.Random(0)
    sysp = prompt(random.Random(42), a.sys) if a.sys else None
    recs = []
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None)) as s:
        if a.mode == "single":
            for _ in range(a.n):
                recs.append(await one(s, a, prompt(rng, a.plen), a.out, sysp))
        elif a.mode == "burst":
            recs = await asyncio.gather(*[one(s, a, prompt(rng, a.plen), a.out, sysp) for _ in range(a.clients)])
        else:
            stop = time.perf_counter() + a.secs

            async def cl(i):
                r = random.Random(i)
                while time.perf_counter() < stop:
                    recs.append(await one(s, a, prompt(r, a.plen), a.out, sysp))
            await asyncio.gather(*[cl(i) for i in range(a.clients)])
    el = time.perf_counter() - t0
    ok = [r for r in recs if r["status"] == "ok"]
    res = {"tag": a.tag, "mode": a.mode, "clients": a.clients, "plen": a.plen, "out": a.out, "n": len(recs), "ok": len(ok),
           "statuses": {k: sum(1 for r in recs if r["status"] == k) for k in {r["status"] for r in recs}},
           "elapsed_s": round(el, 2), "req_per_min": round(len(ok) / el * 60, 2),
           "out_tok_s": round(sum(r["usage"] for r in ok) / el, 1)}
    for m in ("ttft", "tpot", "e2e"):
        for p in (50, 95):
            v = pct([r[m] for r in ok], p)
            res[f"{m}_p{p}"] = None if v is None else round(v, 4)
    errs = [r.get("err") for r in recs if r.get("err")]
    if errs:
        res["first_err"] = errs[0]
    print("BENCH " + json.dumps(res), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
