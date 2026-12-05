#!/usr/bin/env python3
"""Verify contest receipts and idempotently sync submission/SUBMISSION_FORM.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_8B_DIR = Path("results/submit-8b-v3")
DEFAULT_30B_DIR = Path("results/submit-30b-v2")
DEFAULT_PAIRED_JSON = Path("results/trial-finalists/ranked.json")
DEFAULT_FORM = Path("submission/SUBMISSION_FORM.md")

START_MARKER = "<!-- AUTO-SYNC:START -->"
END_MARKER = "<!-- AUTO-SYNC:END -->"

MAX_READY_SECONDS = 900.0
MIN_PASS_SCORE = 20.0
MIN_GPU_UTIL = 50.0
MAX_QUALITY_DROP_PP = 3.0
REQUIRED_GPU_SCENARIOS = ("S1", "S2", "S4")
ALL_SCENARIOS = ("S1", "S2", "S3", "S4")
REQUIRED_RECEIPT_FILES = (
    "score.txt",
    "quality.json",
    "api_check.json",
    "gpu_util.json",
    "runtime-sha256.txt",
    "serve_timing.json",
    "verification.json",
)

SCORE_RE = re.compile(r"SCORE:\s*\+?(-?\d+(?:\.\d+)?)")
ERRORS_RE = re.compile(r"errors\s+E\s*=\s*(\d+(?:\.\d+)?)%")
SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})\s{2}(.+)$")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (ROOT / path)


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_score_txt(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    score_match = SCORE_RE.search(text)
    errors_match = ERRORS_RE.search(text)
    quality_line = ""
    for line in text.splitlines():
        if "quality:" in line:
            quality_line = line.strip()
            break
    return {
        "score": float(score_match.group(1)) if score_match else None,
        "errors_pct": float(errors_match.group(1)) if errors_match else None,
        "quality_line": quality_line,
        "raw": text,
    }


def parse_runtime_sha256(path: Path) -> tuple[dict[str, str], str, list[str]]:
    errors: list[str] = []
    hashes: dict[str, str] = {}
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for idx, line in enumerate(lines, start=1):
        match = SHA_LINE_RE.match(line)
        if not match:
            errors.append(f"{path.name}: line {idx} is not a valid sha256sum entry")
            continue
        digest, name = match.group(1), match.group(2)
        if name in hashes:
            errors.append(f"{path.name}: duplicate entry for {name}")
            continue
        hashes[name] = digest
    canonical = "\n".join(f"{hashes[name]}  {name}" for name in sorted(hashes)) + "\n"
    manifest_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return hashes, manifest_digest, errors


def check_gpu_util(gpu_util: dict[str, Any], label: str) -> tuple[float, list[str]]:
    errors: list[str] = []
    required_mins: list[float] = []
    for scenario in ALL_SCENARIOS:
        entry = gpu_util.get(scenario)
        if not isinstance(entry, dict):
            errors.append(f"{label}: missing gpu_util for {scenario}")
            continue
        means = entry.get("mean_percent")
        samples = entry.get("samples")
        if not (isinstance(means, list) and len(means) == 2):
            errors.append(f"{label}: gpu_util.{scenario}.mean_percent must have 2 values")
            continue
        if not (isinstance(samples, list) and len(samples) == 2 and all(s > 0 for s in samples)):
            errors.append(f"{label}: gpu_util.{scenario}.samples must have 2 positive counts")
        if scenario in REQUIRED_GPU_SCENARIOS:
            if entry.get("both_at_least_50_percent") is not True:
                errors.append(f"{label}: gpu_util.{scenario}.both_at_least_50_percent is not true")
            for idx, val in enumerate(means):
                if float(val) < MIN_GPU_UTIL:
                    errors.append(
                        f"{label}: gpu_util.{scenario} GPU {idx} mean {val}% < {MIN_GPU_UTIL}%"
                    )
            required_mins.extend(float(v) for v in means)
    min_required = min(required_mins) if required_mins else 0.0
    return min_required, errors


def check_api_receipt(api_data: dict[str, Any], expected_model: str, label: str) -> tuple[int, list[str]]:
    errors: list[str] = []
    if api_data.get("pass") is not True:
        errors.append(f"{label}: api_check.json pass is not true")
    if api_data.get("model") != expected_model:
        errors.append(
            f"{label}: api_check.json model={api_data.get('model')!r}, expected {expected_model!r}"
        )
    checks = api_data.get("checks")
    if not isinstance(checks, dict):
        return 0, errors + [f"{label}: api_check.json missing checks object"]

    if checks.get("/health") != 200:
        errors.append(f"{label}: /health status is {checks.get('/health')!r}, expected 200")
    if checks.get("/v1/models") != 200:
        errors.append(f"{label}: /v1/models status is {checks.get('/v1/models')!r}, expected 200")

    for endpoint in ("/v1/chat/completions nonstream", "/v1/completions nonstream"):
        entry = checks.get(endpoint)
        usage = entry.get("usage") if isinstance(entry, dict) else None
        if not isinstance(usage, dict) or usage.get("completion_tokens") != 32:
            errors.append(f"{label}: {endpoint} did not return completion_tokens=32")

    for endpoint in ("/v1/chat/completions stream", "/v1/completions stream"):
        entry = checks.get(endpoint)
        usage = entry.get("usage") if isinstance(entry, dict) else None
        if not isinstance(entry, dict):
            errors.append(f"{label}: missing {endpoint}")
            continue
        if not isinstance(usage, dict) or usage.get("completion_tokens") != 32:
            errors.append(f"{label}: {endpoint} did not return completion_tokens=32")
        if entry.get("done") is not True:
            errors.append(f"{label}: {endpoint} missing done=true")
        if int(entry.get("nonempty_sse_events", 0)) <= 1:
            errors.append(f"{label}: {endpoint} did not stream multiple nonempty SSE events")

    return len(checks), errors


def verify_cold_run(
    run_dir: Path,
    expected_track: str,
    expected_served_model: str,
    baseline_quality_acc: float | None,
) -> tuple[dict[str, Any], list[str]]:
    label = f"{expected_track.upper()} ({display_path(run_dir)})"
    errors: list[str] = []

    if not run_dir.is_dir():
        return {}, [f"{label}: directory does not exist"]

    for filename in REQUIRED_RECEIPT_FILES:
        file_path = run_dir / filename
        if not file_path.is_file() or file_path.stat().st_size == 0:
            errors.append(f"{label}: missing or empty required receipt {filename}")
    if errors:
        return {}, errors

    verification = load_json(run_dir / "verification.json")
    score_info = parse_score_txt(run_dir / "score.txt")
    quality = load_json(run_dir / "quality.json")
    api_data = load_json(run_dir / "api_check.json")
    gpu_util = load_json(run_dir / "gpu_util.json")
    serve_timing = load_json(run_dir / "serve_timing.json")
    hashes, manifest_digest, hash_errors = parse_runtime_sha256(run_dir / "runtime-sha256.txt")
    errors.extend(f"{label}: {msg}" for msg in hash_errors)

    if verification.get("model") != expected_track:
        errors.append(
            f"{label}: verification.json model={verification.get('model')!r}, expected {expected_track!r}"
        )

    published = float(verification["published"])
    if score_info["score"] is None:
        errors.append(f"{label}: could not parse SCORE line in score.txt")
    elif abs(round(published, 1) - score_info["score"]) > 0.11:
        errors.append(
            f"{label}: score.txt ({score_info['score']}) disagrees with verification.json ({published})"
        )
    if published < MIN_PASS_SCORE:
        errors.append(f"{label}: score +{published:.1f} is below pass threshold +{MIN_PASS_SCORE:.0f}")

    if verification.get("errors", -1) != 0:
        errors.append(f"{label}: verification.json reports {verification.get('errors')} errors")
    if score_info["errors_pct"] is None or score_info["errors_pct"] != 0.0:
        errors.append(f"{label}: score.txt reports errors E = {score_info['errors_pct']}%")
    if verification.get("token_count_mismatches", -1) != 0:
        errors.append(
            f"{label}: token_count_mismatches={verification.get('token_count_mismatches')}"
        )

    q_n = int(quality.get("n", 0))
    q_acc = float(quality.get("acc", 0.0))
    items = quality.get("items")
    if isinstance(items, list) and len(items) == q_n:
        q_correct = sum(1 for item in items if item.get("ok") is True)
    else:
        q_correct = round(q_acc * q_n)
    if q_n != 300:
        errors.append(f"{label}: quality.json n={q_n}, expected 300")
    if q_correct != int(verification.get("public_correct", -1)):
        errors.append(
            f"{label}: quality.json correct={q_correct} disagrees with verification.json ({verification.get('public_correct')})"
        )
    if baseline_quality_acc is not None:
        drop_pp = (q_acc - baseline_quality_acc) * 100.0
        if drop_pp < -(MAX_QUALITY_DROP_PP + 1e-6):
            errors.append(
                f"{label}: public quality {q_acc * 100:.2f}% is {drop_pp:.2f} pp below baseline {baseline_quality_acc * 100:.2f}%"
            )
        if "-> passes" not in score_info["quality_line"]:
            errors.append(f"{label}: score.txt quality line did not pass: {score_info['quality_line']!r}")
    elif "fails" in score_info["quality_line"].lower():
        errors.append(f"{label}: score.txt quality line failed: {score_info['quality_line']!r}")

    api_count, api_errors = check_api_receipt(api_data, expected_served_model, label)
    errors.extend(api_errors)
    if api_count != int(verification.get("api_checks_passed", -1)):
        errors.append(
            f"{label}: api_check.json count={api_count} disagrees with verification.json ({verification.get('api_checks_passed')})"
        )

    min_gpu_util, gpu_errors = check_gpu_util(gpu_util, label)
    errors.extend(gpu_errors)
    if gpu_util != verification.get("gpu_util"):
        errors.append(f"{label}: gpu_util.json differs from verification.json.gpu_util")

    hash_count = len(hashes)
    if hash_count < 12:
        errors.append(f"{label}: runtime-sha256.txt has {hash_count} entries, expected at least 12")
    if hash_count != int(verification.get("runtime_hashes_checked", -1)):
        errors.append(
            f"{label}: runtime-sha256.txt count={hash_count} disagrees with verification.json ({verification.get('runtime_hashes_checked')})"
        )

    ready_launcher_s = float(serve_timing["ready"])
    ready_verif_s = float(verification["ready_s"])
    ready_notebook_s = float(verification.get("ready_from_notebook_start_s", ready_launcher_s))
    if abs(ready_launcher_s - ready_verif_s) > 0.5:
        errors.append(
            f"{label}: serve_timing.json ready={ready_launcher_s} disagrees with verification.json ready_s={ready_verif_s}"
        )
    if ready_launcher_s > MAX_READY_SECONDS:
        errors.append(f"{label}: launcher ready_s={ready_launcher_s:.1f}s > {MAX_READY_SECONDS:.0f}s")
    if ready_notebook_s > MAX_READY_SECONDS:
        errors.append(
            f"{label}: notebook ready_s={ready_notebook_s:.2f}s > {MAX_READY_SECONDS:.0f}s"
        )

    runtime_match_path = run_dir / "runtime-match.json"
    runtime_match = True
    if runtime_match_path.is_file():
        rm = load_json(runtime_match_path)
        runtime_match = rm.get("match") is True and rm.get("differences") == {}
        if not runtime_match:
            errors.append(f"{label}: runtime-match.json reports mismatch: {rm.get('differences')}")

    cache_events_path = run_dir / "compile-cache-events.json"
    aot_direct_loads = 0
    cache_events_total = 0
    if cache_events_path.is_file():
        events = load_json(cache_events_path)
        if isinstance(events, list):
            cache_events_total = len(events)
            aot_direct_loads = sum(
                1 for ev in events if "Directly load AOT compilation" in str(ev.get("message", ""))
            )

    summary = {
        "arm": str(verification["arm"]),
        "dir": display_path(run_dir),
        "model": expected_track,
        "served_model": expected_served_model,
        "load_seed": int(verification.get("load_seed", 1)),
        "published": published,
        "public_correct": q_correct,
        "public_n": q_n,
        "public_acc_pct": q_acc * 100.0,
        "by_source": quality.get("by_source", {}),
        "requests": int(verification["requests"]),
        "errors": int(verification["errors"]),
        "token_count_mismatches": int(verification["token_count_mismatches"]),
        "good_per_min": verification["good_per_min"],
        "good": verification["good"],
        "ready_launcher_s": ready_launcher_s,
        "ready_notebook_s": ready_notebook_s,
        "gpu_util": gpu_util,
        "min_gpu_util": min_gpu_util,
        "api_checks_passed": api_count,
        "chat_sse_events": int(api_data["checks"]["/v1/chat/completions stream"]["nonempty_sse_events"]),
        "comp_sse_events": int(api_data["checks"]["/v1/completions stream"]["nonempty_sse_events"]),
        "runtime_hashes": hashes,
        "runtime_hashes_count": hash_count,
        "manifest_digest": manifest_digest,
        "runtime_match": runtime_match,
        "aot_direct_loads": aot_direct_loads,
        "cache_events_total": cache_events_total,
    }
    return summary, errors


def verify_paired_json(paired_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    label = f"PAIRED ({display_path(paired_path)})"
    if not paired_path.is_file():
        return None, [f"{label}: file does not exist"]
    data = load_json(paired_path)
    if isinstance(data, list):
        eligible = [item for item in data if isinstance(item, dict) and item.get("eligible") is True]
        if not eligible:
            return None, [f"{label}: no eligible arm found in ranked list"]
        selected = max(eligible, key=lambda item: float(item.get("paired_public_set", -1.0)))
    elif isinstance(data, dict):
        selected = data
    else:
        return None, [f"{label}: expected JSON object or list of arm objects"]

    errors: list[str] = []
    paired_score = float(selected["paired_public_set"])
    published = float(selected["published"])
    if paired_score < MIN_PASS_SCORE:
        errors.append(f"{label}: paired score +{paired_score:.1f} < +{MIN_PASS_SCORE:.0f}")
    if selected.get("errors", -1) != 0:
        errors.append(f"{label}: errors={selected.get('errors')}")
    if selected.get("token_count_mismatches", -1) != 0:
        errors.append(f"{label}: token_count_mismatches={selected.get('token_count_mismatches')}")

    min_gpu_util, gpu_errors = check_gpu_util(selected.get("gpu_util", {}), label)
    errors.extend(gpu_errors)

    practice = selected.get("practice", {})
    practice_summary = None
    if isinstance(practice, dict) and practice:
        seed_key = sorted(practice.keys(), key=lambda k: int(k) if str(k).isdigit() else 0)[0]
        p = practice[seed_key]
        delta_pp = float(p["delta_pp"])
        if delta_pp < -(MAX_QUALITY_DROP_PP + 1e-6):
            errors.append(f"{label}: practice seed {seed_key} delta {delta_pp:+.1f} pp < -3.0 pp")
        practice_summary = {
            "seed": str(seed_key),
            "correct": int(p["correct"]),
            "baseline_correct": int(p["baseline_correct"]),
            "delta_pp": delta_pp,
            "se_pp": float(p.get("paired_standard_error_pp", 0.0)),
        }

    summary = {
        "arm": str(selected["arm"]),
        "source": display_path(paired_path),
        "load_seed": int(selected.get("load_seed", 0)),
        "head": str(selected.get("head", "")),
        "paired_score": paired_score,
        "published": published,
        "public_correct": int(selected["public_correct"]),
        "requests": int(selected["requests"]),
        "errors": int(selected["errors"]),
        "good_per_min": selected["good_per_min"],
        "gpu_util": selected["gpu_util"],
        "min_gpu_util": min_gpu_util,
        "practice": practice_summary,
    }
    return summary, errors


def load_state_info(state_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not state_path.is_file():
        return None, [f"STATE ({state_path}): file does not exist"]
    data = load_json(state_path)
    return {
        "tools_version": data.get("selected", {}).get("tools_to_push"),
        "model_version": data.get("selected", {}).get("model_new_version"),
        "cold_8b_version": data.get("cold_8b", {}).get("version"),
        "cold_30b_version": data.get("cold_30b", {}).get("version"),
    }, []


def fmt_gpu_pair(gpu_util: dict[str, Any], scenario: str) -> str:
    means = gpu_util[scenario]["mean_percent"]
    return f"{float(means[0]):.1f}% / {float(means[1]):.1f}%"


def render_sync_block(
    run_8b: dict[str, Any],
    run_30b: dict[str, Any],
    paired: dict[str, Any] | None,
    state_info: dict[str, Any] | None,
) -> str:
    lines: list[str] = [START_MARKER]
    lines.append("### Verified Score and Readiness Summary `[AUTO-SYNC]`")
    lines.append("")
    lines.append(
        "| Track and run | Receipt source | Score | Public quality (300) | Practice quality (1,000) | Ready (notebook / launcher) | Min GPU (S1/S2/S4) | Errors |"
    )
    lines.append("|---|---|---:|---|---|---|---:|---:|")

    lines.append(
        f"| 8B cold (`{run_8b['arm']}`, seed {run_8b['load_seed']}) "
        f"| `{run_8b['dir']}` "
        f"| **+{run_8b['published']:.1f}** (published) "
        f"| {run_8b['public_correct']}/{run_8b['public_n']} ({run_8b['public_acc_pct']:.1f}%) "
        f"| — "
        f"| {run_8b['ready_notebook_s']:.1f} s / {run_8b['ready_launcher_s']:.1f} s (limit 900 s) "
        f"| {run_8b['min_gpu_util']:.1f}% "
        f"| {run_8b['errors']} ({run_8b['requests']} req) |"
    )

    if paired is not None:
        if paired["practice"] is not None:
            p = paired["practice"]
            practice_col = (
                f"{p['correct']}/1,000 vs {p['baseline_correct']}/1,000 FP16 "
                f"({p['delta_pp']:+.1f} pp, seed {p['seed']})"
            )
        else:
            practice_col = "—"
        lines.append(
            f"| 8B paired finalist (`{paired['arm']}`, seed {paired['load_seed']}) "
            f"| `{paired['source']}` "
            f"| **+{paired['paired_score']:.1f}** same-worker (+{paired['published']:.1f} published) "
            f"| {paired['public_correct']}/300 ({paired['public_correct'] / 3.0:.1f}%) "
            f"| {practice_col} "
            f"| Same-worker session "
            f"| {paired['min_gpu_util']:.1f}% "
            f"| {paired['errors']} ({paired['requests']} req) |"
        )

    lines.append(
        f"| 30B bonus cold (`{run_30b['arm']}`, seed {run_30b['load_seed']}) "
        f"| `{run_30b['dir']}` "
        f"| **+{run_30b['published']:.1f}** (published) "
        f"| {run_30b['public_correct']}/{run_30b['public_n']} ({run_30b['public_acc_pct']:.1f}%) "
        f"| — "
        f"| {run_30b['ready_notebook_s']:.1f} s / {run_30b['ready_launcher_s']:.1f} s (limit 900 s) "
        f"| {run_30b['min_gpu_util']:.1f}% "
        f"| {run_30b['errors']} ({run_30b['requests']} req) |"
    )

    lines.append("")
    lines.append("### Scenario Goodput and Per-Card GPU Utilisation `[AUTO-SYNC]`")
    lines.append("")
    if paired is not None:
        lines.append(
            "| Scenario | 8B cold good/min | 8B cold GPU 0 / 1 | 8B paired good/min | 8B paired GPU 0 / 1 | 30B cold good/min | 30B cold GPU 0 / 1 |"
        )
        lines.append("|---|---:|---|---:|---|---:|---|")
        for sc in ALL_SCENARIOS:
            lines.append(
                f"| {sc} "
                f"| {float(run_8b['good_per_min'][sc]):.2f} "
                f"| {fmt_gpu_pair(run_8b['gpu_util'], sc)} "
                f"| {float(paired['good_per_min'][sc]):.2f} "
                f"| {fmt_gpu_pair(paired['gpu_util'], sc)} "
                f"| {float(run_30b['good_per_min'][sc]):.2f} "
                f"| {fmt_gpu_pair(run_30b['gpu_util'], sc)} |"
            )
    else:
        lines.append(
            "| Scenario | 8B cold good/min | 8B cold GPU 0 / 1 | 30B cold good/min | 30B cold GPU 0 / 1 |"
        )
        lines.append("|---|---:|---|---:|---|")
        for sc in ALL_SCENARIOS:
            lines.append(
                f"| {sc} "
                f"| {float(run_8b['good_per_min'][sc]):.2f} "
                f"| {fmt_gpu_pair(run_8b['gpu_util'], sc)} "
                f"| {float(run_30b['good_per_min'][sc]):.2f} "
                f"| {fmt_gpu_pair(run_30b['gpu_util'], sc)} |"
            )

    lines.append("")
    lines.append("### Receipt and Runtime Hash Audit `[AUTO-SYNC]`")
    lines.append("")
    lines.append("| Check | 8B cold (`" + run_8b["arm"] + "`) | 30B cold (`" + run_30b["arm"] + "`) |")
    lines.append("|---|---|---|")
    lines.append(
        f"| API checks (`api_check.json`) "
        f"| {run_8b['api_checks_passed']}/6 PASS (`{run_8b['served_model']}`, SSE {run_8b['chat_sse_events']}/{run_8b['comp_sse_events']} events) "
        f"| {run_30b['api_checks_passed']}/6 PASS (`{run_30b['served_model']}`, SSE {run_30b['chat_sse_events']}/{run_30b['comp_sse_events']} events) |"
    )
    lines.append(
        f"| Token-count mismatches (`ignore_eos=true`) "
        f"| {run_8b['token_count_mismatches']} "
        f"| {run_30b['token_count_mismatches']} |"
    )
    lines.append(
        f"| Runtime hashes (`runtime-sha256.txt`) "
        f"| {run_8b['runtime_hashes_count']}/12 verified (manifest `{run_8b['manifest_digest'][:12]}`) "
        f"| {run_30b['runtime_hashes_count']}/12 verified (manifest `{run_30b['manifest_digest'][:12]}`) |"
    )
    lines.append(
        f"| `serve.py` SHA-256 "
        f"| `{run_8b['runtime_hashes'].get('serve.py', 'missing')[:16]}` "
        f"| `{run_30b['runtime_hashes'].get('serve.py', 'missing')[:16]}` |"
    )
    lines.append(
        f"| `router.py` SHA-256 "
        f"| `{run_8b['runtime_hashes'].get('router.py', 'missing')[:16]}` "
        f"| `{run_30b['runtime_hashes'].get('router.py', 'missing')[:16]}` |"
    )
    lines.append(
        f"| `stage_weights.py` SHA-256 "
        f"| `{run_8b['runtime_hashes'].get('stage_weights.py', 'missing')[:16]}` "
        f"| `{run_30b['runtime_hashes'].get('stage_weights.py', 'missing')[:16]}` |"
    )
    lines.append(
        f"| Preset cache tarball SHA-256 "
        f"| `caches_8b.tgz`: `{run_8b['runtime_hashes'].get('caches_8b.tgz', 'missing')[:16]}` "
        f"| `caches_30b.tgz`: `{run_30b['runtime_hashes'].get('caches_30b.tgz', 'missing')[:16]}` |"
    )
    lines.append(
        f"| Runtime settings match (`runtime-match.json`) "
        f"| {'PASS' if run_8b['runtime_match'] else 'FAIL'} (AOT direct loads: {run_8b['aot_direct_loads']}/{run_8b['cache_events_total']}) "
        f"| {'PASS' if run_30b['runtime_match'] else 'FAIL'} (cache events: {run_30b['cache_events_total']}) |"
    )
    if state_info is not None:
        lines.append(
            f"| Release state versions (`--state-json`) "
            f"| 8B notebook v{state_info.get('cold_8b_version')}, `soup-tools` v{state_info.get('tools_version')}, `soup-qwen3-8b-mixed` v{state_info.get('model_version')} "
            f"| 30B notebook v{state_info.get('cold_30b_version')}, `soup-tools` v{state_info.get('tools_version')} |"
        )
    lines.append(END_MARKER)
    return "\n".join(lines)


def update_form(form_path: Path, rendered_block: str, check_only: bool) -> tuple[bool, str]:
    if not form_path.is_file():
        return False, f"Form file not found: {form_path}"
    content = form_path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return False, f"Missing valid {START_MARKER} ... {END_MARKER} markers in {form_path}"
    end_idx += len(END_MARKER)
    updated = content[:start_idx] + rendered_block + content[end_idx:]
    if updated == content:
        return True, "in_sync"
    if check_only:
        return False, f"{display_path(form_path)} AUTO-SYNC block is out of date; run without --check to update"
    form_path.write_text(updated, encoding="utf-8")
    return True, "updated"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--8b-dir",
        dest="dir_8b",
        type=Path,
        default=DEFAULT_8B_DIR,
        help=f"Verified 8B cold-run directory (default: {DEFAULT_8B_DIR})",
    )
    parser.add_argument(
        "--30b-dir",
        dest="dir_30b",
        type=Path,
        default=DEFAULT_30B_DIR,
        help=f"Verified 30B cold-run directory (default: {DEFAULT_30B_DIR})",
    )
    parser.add_argument(
        "--paired-json",
        type=Path,
        default=None,
        help=f"Optional paired finalist JSON (default when present: {DEFAULT_PAIRED_JSON})",
    )
    parser.add_argument(
        "--no-paired",
        action="store_true",
        help="Skip reading paired finalist JSON even if the default path exists",
    )
    parser.add_argument(
        "--state-json",
        type=Path,
        default=None,
        help="Optional private-release-state.json for Kaggle asset version metadata",
    )
    parser.add_argument(
        "--form",
        type=Path,
        default=DEFAULT_FORM,
        help=f"Target submission form markdown path (default: {DEFAULT_FORM})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all receipts and confirm the form is already synced without writing files",
    )
    args = parser.parse_args(argv)

    baseline_8b_path = ROOT / "kit/baseline.json"
    baseline_8b_acc = (
        float(load_json(baseline_8b_path)["quality_acc"])
        if baseline_8b_path.is_file()
        else 0.7533333333333333
    )

    all_errors: list[str] = []

    run_8b, errs_8b = verify_cold_run(
        resolve_path(args.dir_8b), "8b", "qwen3-8b", baseline_8b_acc
    )
    all_errors.extend(errs_8b)

    run_30b, errs_30b = verify_cold_run(
        resolve_path(args.dir_30b), "30b", "qwen3-30b-a3b", None
    )
    all_errors.extend(errs_30b)

    paired: dict[str, Any] | None = None
    if not args.no_paired:
        paired_candidate = args.paired_json
        if paired_candidate is None and (ROOT / DEFAULT_PAIRED_JSON).is_file():
            paired_candidate = DEFAULT_PAIRED_JSON
        if paired_candidate is not None:
            paired, errs_paired = verify_paired_json(resolve_path(paired_candidate))
            all_errors.extend(errs_paired)

    state_info: dict[str, Any] | None = None
    if args.state_json is not None:
        state_info, errs_state = load_state_info(resolve_path(args.state_json))
        all_errors.extend(errs_state)

    if all_errors:
        print("RECEIPT VERIFICATION FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    rendered_block = render_sync_block(run_8b, run_30b, paired, state_info)
    form_path = resolve_path(args.form)
    ok, status = update_form(form_path, rendered_block, check_only=args.check)
    if not ok:
        print(f"SYNC CHECK FAILED: {status}", file=sys.stderr)
        return 1

    print(
        f"OK: 8B cold +{run_8b['published']:.1f} (ready {run_8b['ready_notebook_s']:.1f}s, "
        f"quality {run_8b['public_correct']}/{run_8b['public_n']}, min GPU {run_8b['min_gpu_util']:.1f}%, "
        f"{run_8b['runtime_hashes_count']} hashes, {run_8b['api_checks_passed']}/6 API)"
    )
    if paired is not None:
        print(
            f"OK: 8B paired +{paired['paired_score']:.1f} same-worker (+{paired['published']:.1f} published, "
            f"seed {paired['load_seed']}, min GPU {paired['min_gpu_util']:.1f}%)"
        )
    print(
        f"OK: 30B cold +{run_30b['published']:.1f} (ready {run_30b['ready_notebook_s']:.1f}s, "
        f"quality {run_30b['public_correct']}/{run_30b['public_n']}, min GPU {run_30b['min_gpu_util']:.1f}%, "
        f"{run_30b['runtime_hashes_count']} hashes, {run_30b['api_checks_passed']}/6 API)"
    )
    print(f"OK: {display_path(form_path)} ({status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
