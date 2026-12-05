"""Audit the trace, reconstruct prompt sizes, and fit the step model."""

import argparse
import datetime as dt
import json
import re
import statistics as st
import sys
from pathlib import Path

from workload import CFG, ROOT, SYS, active, clients

sys.path.insert(0, str(ROOT / "kit"))
import itertools

from score import pct, scenario_stats


def produced(r, t):
    if t < r["first"]:
        return 0
    if t >= r["last"]:
        return r["usage"]
    return 1 + (r["usage"] - 1) * (t - r["first"]) / (r["last"] - r["first"])


def tail_work(rows, win, late):
    # Approximate a shared decode clock. Denser batches give fewer tokens/second.
    # Normalize each segment integral to the actual token count of that request.
    edges = sorted({win} | {r[t] for r in rows for t in ("first", "last")})
    clock = {edges[0]: 0.0}
    equal_share = 0.0
    for a, b in itertools.pairwise(edges):
        middle = (a + b) / 2
        n = sum(r["first"] <= middle < r["last"] for r in rows)
        n_late = sum(r["first"] <= middle < r["last"] for r in late)
        duration = b - a
        clock[b] = clock[a] + duration / (0.022 + 0.000553 * n)
        if n and b <= win:
            equal_share += duration * n_late / n
    estimated = sum(
        1
        + (r["usage"] - 1)
        * (clock[win] - clock[r["first"]])
        / (clock[r["last"]] - clock[r["first"]])
        for r in late
        if r["first"] <= win
    )
    return round(estimated), round(equal_share, 2)


def audit(run):
    for sc, rows in sorted(run["records"].items()):
        w = run["windows_s"][sc]
        good = scenario_stats(sc, rows, w)
        late = [r for r in rows if r["end"] > w]
        print(sc, good)
        print(
            "late token demand / estimated before cutoff / all tokens before cutoff",
            sum(r["want"] for r in late),
            round(sum(produced(r, w) for r in late)),
            round(sum(produced(r, w) for r in rows)),
        )
        print(
            "batch-adjusted late tokens, equal-share decode seconds",
            tail_work(rows, w, late),
        )
        for scope in (rows, [r for r in rows if r["end"] <= w]):
            print(
                "SLO failures",
                {
                    m: sum(r[m] is None or r[m] > limit for r in scope)
                    for m, limit in CFG["slo"][sc].items()
                },
            )
        if sc in ("S3", "S4"):
            bins = [[] for _ in range(5)]
            for r in rows:
                b = sum(
                    max(0, min(o["last"], r["last"]) - max(o["first"], r["first"]))
                    for o in rows
                ) / (r["last"] - r["first"])
                bins[sum(b >= cut for cut in (8, 16, 32, 48))].append(r["tpot"] * 1000)
            print(
                "TPOT ms by mean streaming occupancy (<8, <16, <32, <48, 48+):",
                [(len(z), pct(z, 50), pct(z, 95)) for z in bins],
            )
        # S2 has one start cohort. Split by end time to show the eight group admissions.
        field = "end" if sc == "S2" else "start"
        width = {"S1": 60, "S2": 30, "S3": 75, "S4": 30}[sc]
        for i in range(4):
            q = [r for r in rows if i * width <= r[field] < (i + 1) * width]
            if q:
                print(
                    i * width,
                    len(q),
                    *(
                        round(pct([r[m] for r in q], p) * scale, 3)
                        for m, scale in [("ttft", 1), ("tpot", 1000), ("e2e", 1)]
                        for p in (50, 95)
                    ),
                )


def reconstruct(run, pool, sc):
    # The generator has no client IDs. Match the next seeded want and the earliest
    # permitted wake-up. Tied initial requests are created in client-id order.
    cl = clients(sc, run["meta"]["seed"], pool)
    state = [c.next() for c in cl]
    wake = [0.0] * len(cl)
    out = []
    for r in sorted(run["records"][sc], key=lambda r: r["start"]):
        options = []
        for i, s in enumerate(state):
            if s[1] != r["want"] or wake[i] > r["start"] + 0.002:
                continue
            at = wake[i]
            if sc == "S4":
                while at < 120 and i >= active(at, 120):
                    at += 0.2
            options.append((abs(at - r["start"]), i))
        if not options:
            raise ValueError(f"unmatched {sc} request {r}")
        error, i = min(options)
        uid, want, shared, hist, last_chars, last_tokens = state[i]
        total = pool["chars"][uid] + len(SYS) * shared + hist
        out.append(
            dict(
                r,
                cid=i,
                uid=uid,
                shared=shared,
                total=total,
                hist=hist,
                new_user=pool["chars"][uid],
                last_chars=last_chars,
                user_tokens=pool["tokens"][uid],
                last_tokens=last_tokens,
                wake_error=error,
            )
        )
        cl[i].finish(uid, want, r["nchar"])
        state[i] = cl[i].next()
        wake[i] = r["end"]
    return out


def classify(run, pool):
    if run["meta"]["seed"] != 1:
        raise ValueError("Prepared S2 document lengths use public seed 1")
    from collections import OrderedDict

    # Use identities for missing assistant strings. Within a dialog the identity
    # persists. Across clients two equal completions are conservatively distinct.
    cache = OrderedDict()
    previous = {}
    for sc in ("S3", "S1", "S2", "S4"):
        rows = []
        if sc == "S3":
            import random

            rng = random.Random(run["meta"]["seed"] + 3)
            for r in sorted(run["records"][sc], key=lambda r: r["start"]):
                uid = rng.choice(pool["s3"])
                rows.append((r, [("u", uid, pool["chars"][uid])]))
        elif sc == "S2":
            for i, (r, n) in enumerate(
                zip(run["records"][sc], pool["doc_chars"], strict=True)
            ):
                rows.append((r, [("doc", i, n)]))
        else:
            for n, r in enumerate(reconstruct(run, pool, sc)):
                pre = (
                    previous[r["cid"]]
                    if r["hist"]
                    else ([("system", 0, len(SYS))] if r["shared"] else [])
                )
                msgs = pre + [("u", r["uid"], r["new_user"])]
                previous[r["cid"]] = msgs + [("a", n, r["nchar"])]
                rows.append((r, msgs))
        events = sorted(
            (r[t], event, i)
            for i, (r, _) in enumerate(rows)
            for t, event in [("start", 1), ("end", 0)]
        )
        sizes = {}
        for _, event, i in events:
            msgs = rows[i][1]
            prefixes = [tuple(msgs[: j + 1]) for j in range(len(msgs))]
            if event == 0:
                for k in prefixes:
                    cache[k] = None
                    cache.move_to_end(k)
                    if len(cache) > 4096:
                        cache.popitem(last=False)
            else:
                reuse = max((len(k) for k in prefixes if k in cache), default=0)
                for k in prefixes[:reuse]:
                    if k in cache:
                        cache.move_to_end(k)
                sizes[i] = sum(k[2] for k in msgs[reuse:])
        print(
            sc,
            "total/prefix long",
            [
                (
                    th,
                    sum(sum(m[2] for m in msgs) >= th for _, msgs in rows),
                    sum(n >= th for n in sizes.values()),
                )
                for th in [4000, 6000, 8000, 10000]
            ],
            "min/max new",
            min(sizes.values()),
            max(sizes.values()),
        )
        if sc in ("S1", "S4"):
            print(
                "max wake error, mean user / previous answer tokens",
                max(r["wake_error"] for r, _ in rows),
                st.mean(r["user_tokens"] for r, _ in rows),
                st.mean(r["last_tokens"] for r, _ in rows),
            )
            events2 = sorted(
                (r[t], v)
                for r, _ in rows
                if r["total"] >= 10000
                for t, v in [("start", 1), ("end", -1)]
            )
            import itertools

            print(
                "peak concurrent raw long",
                max(itertools.accumulate(v for _, v in events2), default=0),
            )


def fit(run, logfile):
    import numpy as np
    from scipy.optimize import lsq_linear

    t0 = dt.datetime.strptime(run["meta"]["started"], "%Y-%m-%d %H:%M:%S")
    starts = {}
    elapsed = 0.0
    for sc, rows in run["records"].items():
        starts[sc] = elapsed
        elapsed += max(r["end"] for r in rows) + 5
    logs = re.compile(
        r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput: ([.\d]+).*Avg generation throughput: ([.\d]+).*Running: (\d+)"
    )
    obs = []
    for line in logfile.read_text().splitlines():
        m = logs.search(line)
        if not m:
            continue
        wall = dt.datetime.strptime(f"{t0.year}-{m[1]}", "%Y-%m-%d %H:%M:%S")
        for sc in ("S4", "S1"):
            end = (wall - t0).total_seconds() - starts[sc]
            if not 13 < end < run["windows_s"][sc] - 1:
                continue
            rows = run["records"][sc]
            b = (
                sum(
                    max(0, min(r["last"], end) - max(r["first"], end - 10))
                    for r in rows
                )
                / 10
            )
            obs.append((sc, b, float(m[2]), float(m[3])))
    # One second of engine time = decode steps/s * fixed step cost +
    # generated tokens/s * marginal cost + processed prompt tokens/s * prefill cost.
    X = np.array([[g / b, g, p] for _, b, p, g in obs])
    coeff = lsq_linear(
        X, np.ones(len(obs)), bounds=([0.012, 0.0001, 0.00015], [0.035, 0.002, 0.001])
    ).x
    print(
        "fit fixed sec, sec/seq, sec/prefill token",
        coeff,
        "time fraction RMSE",
        np.sqrt(np.mean((X @ coeff - 1) ** 2)),
    )
    for sc in ("S1", "S4"):
        obs_sc = [o for o in obs if o[0] == sc]
        print(
            sc,
            "bins",
            len(obs_sc),
            "range avg batch",
            *(f(x[1] for x in obs_sc) for f in (min, max)),
            "mean processed prompt tok/s",
            st.mean(x[2] for x in obs_sc),
        )
    return coeff


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=ROOT / "results/full-l/run.json")
    ap.add_argument("--pool", type=Path)
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    run = json.loads(args.run.read_text())
    audit(run)
    if args.pool:
        classify(run, json.loads(args.pool.read_text()))
    if args.fit:
        fit(run, args.run.with_name("engine.log"))
