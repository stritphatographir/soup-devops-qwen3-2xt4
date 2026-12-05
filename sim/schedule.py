"""Discrete events for one TP2 engine, the long-prompt group gate, and closed-loop clients."""

import argparse
import heapq
import json
import math
import random
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

from analyze import pct, reconstruct
from workload import CFG, ROOT, SYS, active, clients


@dataclass(frozen=True)
class Policy:
    order: str = "fcfs"
    cap: int = 64
    budget: int = 2048
    router_cap: int = 1024
    threshold: int = 10000
    prefix: bool = False
    group: int = 8
    taper: bool = False


@dataclass(frozen=True)
class Timing:
    base: float = 0.02200
    per_seq: float = 0.000553
    prefill: float = 0.000527
    singleton: float = 0.01551
    frontend: float = 0.070
    # Effective overhead includes the chat template, unmatched KV blocks and prefix misses.
    prompt_extra: int = 20
    speed_factor: float = 1.0


@dataclass(eq=False)
class Job:
    start: float
    cid: int
    uid: int
    want: int
    total: int
    long: bool
    prompt: int
    answer_chars: int
    tokens: int = 0
    first: float | None = None
    end: float | None = None
    in_window_tokens: int = 0
    last_step: float = 0.0
    cache_key: tuple | None = None


def simulate(sc, seed, pool, policy, timing, ratios, answers):
    cl = clients(sc, seed, pool)
    win = CFG["windows_s"][sc]
    slo = CFG["slo"][sc]
    events, routed, waiting, running, jobs = [], [], [], [], []
    turn = [0] * len(cl)
    shape_rng = [random.Random(110019 * seed + i) for i in range(len(cl))]
    group_long = 0
    group_open = True
    system_cached = False
    completed_users = set()
    t = 0.0
    recent_peaks = deque()

    def next_poll(i, at):
        # A busy client finishes even after it has left the active set.
        if sc == "S4" and i >= active(at, win):
            if at >= win / 2:
                return
            first_active = (i + 1) * win / (2 * len(cl))
            # Modeled 10 us loop overhead avoids an artificial wake exactly at the peak.
            poll = 0.20001
            at += poll * max(0, math.ceil((first_active - at) / poll - 1e-10))
            if i >= active(at, win):
                at += poll
            if i >= active(at, win):
                return
        if at < win:
            heapq.heappush(events, (at, i))

    def order(job):
        if policy.order == "sjf":
            return job.want, job.start
        if policy.order == "srpt":
            return job.want - job.tokens, job.start
        return job.start, job.cid

    for i in range(len(cl)):
        next_poll(i, 0.0)
    while events or running or routed or waiting:
        if not (running or routed or waiting):
            t = max(t, events[0][0] + timing.frontend)
        while events and events[0][0] + timing.frontend <= t + 1e-8:
            start, i = heapq.heappop(events)
            uid, want, shared, hist, last_chars, last_tokens = cl[i].next()
            chars = pool["chars"][uid]
            total = chars + shared * len(SYS) + hist
            fresh = (
                chars + last_chars + (len(SYS) if shared and not system_cached else 0)
            )
            repeat = not hist and (shared, uid) in completed_users
            if repeat:
                fresh = 0
            size = fresh if policy.prefix else total
            tokens = (
                0 if repeat else pool["tokens"][uid] + last_tokens
            ) + timing.prompt_extra
            if shared and not system_cached:
                tokens += pool["system_tokens"]
                # Later arrivals can reuse the common prefix. Simultaneous cold
                # requests in the first dispatch still incur some duplicated work.
                system_cached = True
            key = (i, turn[i])
            chars_out = answers.get(key) if seed == 1 else None
            if chars_out is None:
                chars_out = round(want * shape_rng[i].choice(ratios))
            job = Job(
                start, i, uid, want, total, size >= policy.threshold, tokens, chars_out
            )
            job.cache_key = None if hist else (shared, uid)
            jobs.append(job)
            routed.append(job)
            turn[i] += 1

        # The production router sorts blocked long tickets by total tokens + output.
        # An explicit router cap can use the experimental output-length order.
        if routed:
            router_key = (
                (lambda j: (math.ceil(j.total / 3.5) + j.want, j.start))
                if policy.router_cap > 64
                else order
            )
            # At idle, arrivals are immediately granted in arrival order.
            ordered = (
                routed
                if not running and not waiting
                else sorted(routed, key=router_key)
            )
            for j in list(ordered):
                if len(waiting) + len(running) >= policy.router_cap:
                    break
                if j.long and (not group_open or group_long >= policy.group):
                    continue
                routed.remove(j)
                waiting.append(j)
                group_long += int(j.long)
                if group_long >= policy.group:
                    group_open = False

        if (
            policy.order == "srpt"
            and waiting
            and len(running) + len(waiting) > policy.cap
        ):
            # Ideal cost-free suspension with retained KV. Router priority alone
            # cannot pause and resume a stream after the engine admits it.
            ranked = sorted(running + waiting, key=order)
            running, waiting = ranked[: policy.cap], ranked[policy.cap :]
        elif waiting and len(running) < policy.cap:
            waiting.sort(key=order)
            n = policy.cap - len(running)
            running.extend(waiting[:n])
            del waiting[:n]
        if not running:
            continue
        # Each existing decoder gets a token. Remaining step slots go to prefill.
        decoding = [j for j in running if not j.prompt]
        if policy.taper:
            load = len(running) + len(waiting) + len(routed)
            while recent_peaks and recent_peaks[0][0] < t - 10:
                recent_peaks.popleft()
            while recent_peaks and recent_peaks[-1][1] <= load:
                recent_peaks.pop()
            recent_peaks.append((t, load))
            if 4 <= load <= 32 and recent_peaks[0][1] >= load + 4:
                # Use recent load alone. Keep all KV resident and serve each
                # paused sequence at least once per half second (step granularity).
                ranked = sorted(decoding, key=lambda j: j.want - j.tokens)
                n = math.ceil(len(ranked) * 0.75)
                decoding = ranked[:n] + [
                    j for j in ranked[n:] if t - j.last_step >= 0.5
                ]
        residual = policy.budget - len(decoding)
        pref = 0
        for j in running:
            if not j.prompt or residual <= 0:
                continue
            amount = min(j.prompt, residual)
            residual -= amount
            j.prompt -= amount
            pref += amount
            if not j.prompt:
                decoding.append(j)  # final prefill logits produce token 1
        n = len(decoding)
        fixed = (
            timing.singleton
            if n == 1 and not pref
            else timing.base + timing.per_seq * n
        )
        t += timing.speed_factor * (fixed + timing.prefill * pref)
        for j in decoding:
            j.tokens += 1
            j.last_step = t
            if t <= win:
                j.in_window_tokens += 1
            if j.first is None:
                j.first = t
            if j.tokens == j.want:
                j.end = t
                running.remove(j)
                if j.long:
                    group_long -= 1
                    group_open = group_long == 0 or group_open
                if j.cache_key is not None:
                    completed_users.add(j.cache_key)
                cl[j.cid].finish(j.uid, j.want, j.answer_chars)
                next_poll(j.cid, t + 0.003)
    inside = [j for j in jobs if j.end <= win]
    ttft = lambda j: j.first - j.start
    tpot = lambda j: (j.end - j.first) / (j.want - 1)
    good = sum(ttft(j) <= slo["ttft"] and tpot(j) <= slo["tpot"] for j in inside)
    return {
        "gpm": good * 60 / win,
        "starts": len(jobs),
        "late": len(jobs) - len(inside),
        "ttft_fail": sum(ttft(j) > slo["ttft"] for j in inside),
        "tpot_fail": sum(tpot(j) > slo["tpot"] for j in inside),
        "late_work": sum(j.in_window_tokens for j in jobs if j.end > win),
        "ttft50": pct(list(map(ttft, inside)), 50),
        "ttft95": pct(list(map(ttft, inside)), 95),
        "tpot50": pct(list(map(tpot, inside)), 50),
        "tpot95": pct(list(map(tpot, inside)), 95),
    }


def policies():
    base = Policy()
    yield "baseline", base
    for cap in [24, 32, 48, 60, 64]:
        for order in ["fcfs", "sjf", "srpt"]:
            if cap == 64 and order == "fcfs":
                continue
            yield f"{order}-{cap}", replace(base, cap=cap, order=order)
    yield "taper-srpt", replace(base, taper=True)
    for budget in [128, 512, 1024]:
        yield f"budget-{budget}", replace(base, budget=budget)
    for cap in [32, 48, 60]:
        yield f"router-sjf-{cap}", replace(base, router_cap=cap, order="sjf")
    for th in [4000, 6000, 8000]:
        yield f"prefix-{th}", replace(base, threshold=th, prefix=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pool", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--speed-factors", type=float, nargs="+", default=[1.0])
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--fixed-ms", type=float, default=22.0)
    ap.add_argument("--prefill-us", type=float, default=527.0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    pool = json.loads(args.pool.read_text())
    rows = json.loads((ROOT / "results/full-l/run.json").read_text())
    trace = reconstruct(rows, pool, "S1")
    lookup = {}
    for r in trace:
        lookup.setdefault(r["cid"], []).append(r["nchar"])
    answers = {(cid, t): n for cid, v in lookup.items() for t, n in enumerate(v)}
    ratios = [r["nchar"] / r["want"] for r in trace]
    results = []
    for seed in args.seeds:
        for speed in args.speed_factors:
            for name, p in policies():
                if args.policies and name not in args.policies:
                    continue
                pair = {
                    sc: simulate(
                        sc,
                        seed,
                        pool,
                        p,
                        replace(
                            Timing(),
                            speed_factor=speed,
                            base=args.fixed_ms / 1000,
                            prefill=args.prefill_us / 1e6,
                        ),
                        ratios,
                        answers,
                    )
                    for sc in ("S1", "S4")
                }
                results.append(dict(seed=seed, speed=speed, policy=name, **pair))
                print(
                    seed,
                    speed,
                    name,
                    *(
                        f"{sc}: {v['gpm']:.2f} good/min, {v['ttft_fail']} TTFT fails, {v['late_work']} late tokens"
                        for sc, v in pair.items()
                    ),
                    flush=True,
                )
    if args.json:
        args.json.write_text(json.dumps(results))
