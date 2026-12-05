"""Contest score from a loadgen log (and a quality result).

    python score.py --run run.json --quality quality.json            # your score against the published baseline
    python score.py --make-baseline r1.json r2.json r3.json --quality q1.json q2.json q3.json --out baseline.json

A request is "good" when it finished inside its scenario window with the full max_tokens and met every threshold
of that scenario. G_i = good requests / window. Errors E: 5xx and other HTTP errors, broken or stalled streams,
short answers, missing usage — over all scenarios. 429 is not an error; a request that did not finish inside
the window is simply not good.

Score = max(0, 100 * (Q * (1 - E) * prod_i (max(G_i, 0.1 * G_i_base) / G_i_base) ** w_i - 1))
The baseline scores 0; the pass mark is +20.
"""
import argparse, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "contest.json")))
NOT_ERRORS = ("ok", "timeout")


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))]


def scenario_stats(sc, recs, win):
    slo = CFG["slo"][sc]
    ok = [r for r in recs if r["status"] == "ok" and r["end"] is not None and r["end"] <= win]
    good = 0
    for r in ok:
        if "ttft" in slo and (r["ttft"] is None or r["ttft"] > slo["ttft"]): continue
        if "tpot" in slo and (r["tpot"] is None or r["tpot"] > slo["tpot"]): continue
        if "e2e" in slo and (r["e2e"] is None or r["e2e"] > slo["e2e"]): continue
        good += 1
    errs = [r for r in recs if r["status"] not in NOT_ERRORS]
    kinds = {}
    for r in recs:
        kinds[r["status"]] = kinds.get(r["status"], 0) + 1
    return {"requests": len(recs), "ok_in_window": len(ok), "good": good, "window_s": win,
            "goodput_per_min": good / win * 60, "errors": len(errs), "statuses": kinds,
            "ttft_p50": pct([r["ttft"] for r in ok], 50), "ttft_p95": pct([r["ttft"] for r in ok], 95),
            "tpot_p50": pct([r["tpot"] for r in ok], 50), "tpot_p95": pct([r["tpot"] for r in ok], 95),
            "e2e_p50": pct([r["e2e"] for r in ok], 50), "e2e_p95": pct([r["e2e"] for r in ok], 95),
            "out_tok_per_s": sum(r["usage"] or 0 for r in ok) / win}


def run_stats(path):
    run = json.load(open(path))
    if run["meta"].get("scale_time", 1) != 1 or run["meta"].get("scale_clients", 1) != 1:
        print(f"! {path}: smoke-test run (scaled windows or clients), the score is not comparable")
    stats = {sc: scenario_stats(sc, recs, run["windows_s"][sc]) for sc, recs in run["records"].items()}
    total = sum(s["requests"] for s in stats.values())
    errors = sum(s["errors"] for s in stats.values())
    return stats, (errors / total if total else 1.0)


def fmt(x, unit="", k=1.0, nd=2):
    return "—" if x is None else f"{x * k:.{nd}f}{unit}"


def print_table(stats):
    print(f"{'':4} {'requests':>8} {'good':>6} {'good/min':>9} {'errors':>7} {'TTFT p50/p95, s':>17} {'TPOT p50/p95, ms':>18} {'E2E p50, s':>11}")
    for sc in sorted(stats):
        s = stats[sc]
        print(f"{sc:4} {s['requests']:>8} {s['good']:>6} {s['goodput_per_min']:>9.2f} {s['errors']:>7} "
              f"{fmt(s['ttft_p50']):>8}/{fmt(s['ttft_p95']):<8} {fmt(s['tpot_p50'], k=1000, nd=0):>9}/{fmt(s['tpot_p95'], k=1000, nd=0):<8} "
              f"{fmt(s['e2e_p50'], nd=1):>11}")


def load_baseline(base_path, base_quality):
    """baseline.json from --make-baseline, or a loadgen log of the baseline run in the same session (final run)."""
    base = json.load(open(base_path))
    if "records" not in base:
        return base
    stats, _ = run_stats(base_path)
    print("baseline in the same session:")
    print_table(stats)
    return {"goodput_per_min": {sc: s["goodput_per_min"] for sc, s in stats.items()},
            "quality_acc": json.load(open(base_quality))["acc"] if base_quality else json.load(open(os.path.join(HERE, "baseline.json")))["quality_acc"]}


def score(path, quality_path, base_path, base_quality=None):
    stats, E = run_stats(path)
    print_table(stats)
    base = load_baseline(base_path, base_quality)
    prod, missing = 1.0, []
    for sc, w in CFG["weights"].items():
        if sc not in stats:
            missing.append(sc); continue
        b = base["goodput_per_min"][sc]
        r = max(stats[sc]["goodput_per_min"], CFG["floor"] * b) / b
        prod *= r ** w
        print(f"{sc}: {stats[sc]['goodput_per_min']:.2f} good/min vs {b:.2f} for the baseline -> x{r:.2f}")
    Q, qnote = 1, "not checked"
    if quality_path and base.get("quality_acc") is None:
        qnote = "baseline quality not measured yet"
    elif quality_path:
        acc = json.load(open(quality_path))["acc"]
        Q = 1 if acc >= base["quality_acc"] - CFG["quality_margin"] else 0
        qnote = f"{acc:.1%} vs {base['quality_acc']:.1%} for the baseline -> {'passes' if Q else 'does NOT pass'}"
    s = max(0.0, 100 * (Q * (1 - E) * prod - 1))
    print(f"errors E = {E:.1%}; quality: {qnote}")
    if missing:
        print(f"! missing scenarios {','.join(missing)}: the score is computed without them and is not comparable")
    print(f"SCORE: {s:+.1f} (pass threshold +{CFG['pass_score']})")
    return s


def make_baseline(runs, qualities, out):
    per = [run_stats(p)[0] for p in runs]
    for p, s in zip(runs, per):
        print(f"--- {p}"); print_table(s)
    res = {"runs": runs, "goodput_per_min": {}, "spread": {}, "p50": {}}
    for sc in CFG["weights"]:
        g = [s[sc]["goodput_per_min"] for s in per if sc in s]
        res["goodput_per_min"][sc] = st.median(g)
        res["spread"][sc] = {"min": min(g), "max": max(g), "rel_range": (max(g) - min(g)) / st.median(g) if st.median(g) else None}
        res["p50"][sc] = {m: st.median([s[sc][m] for s in per if s[sc][m] is not None] or [0]) for m in ("ttft_p50", "tpot_p50", "e2e_p50")}
    accs = [json.load(open(q))["acc"] for q in qualities]
    res["quality_acc"] = st.mean(accs) if accs else None
    res["quality_runs"] = accs
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("goodput_per_min", "spread", "quality_acc", "quality_runs")}, indent=1, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--quality", nargs="*", default=[])
    ap.add_argument("--baseline", default=os.path.join(HERE, "baseline.json"),
                    help="baseline.json, or the loadgen log of the baseline run from the same session")
    ap.add_argument("--baseline-quality", help="quality.json of that same-session baseline run")
    ap.add_argument("--make-baseline", nargs="*")
    ap.add_argument("--out", default="baseline.json")
    a = ap.parse_args()
    if a.make_baseline:
        make_baseline(a.make_baseline, a.quality, a.out)
    else:
        score(a.run, a.quality[0] if a.quality else None, a.baseline, a.baseline_quality)
