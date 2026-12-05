"""Apply the deliverable to a temporary router, then exercise its real entry points."""

import asyncio
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def router(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("patched")
    (scratch / "router").mkdir()
    path = scratch / "router/router.py"
    shutil.copyfile(ROOT / "router/router.py", path)
    subprocess.run(
        ["git", "apply", str(ROOT / "sim/router_prefix_estimator.patch")],
        cwd=scratch,
        check=True,
    )
    spec = importlib.util.spec_from_file_location("patched_router", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def msg(role, text):
    return {"role": role, "content": text}


def test_cached_history_and_exact_threshold(router):
    cfg = router.options(["--long-chars", "10"])
    est = router.PrefixEstimator(10)
    old = [msg("system", "ä" * 15), msg("user", "question")]
    initial = router.describe({"messages": old}, cfg, est)
    assert initial.long
    assert router.describe(
        {"messages": old}, cfg, est
    ).long  # simultaneous cold request
    est.remember(initial.prefixes)
    chat = old + [msg("assistant", "12345"), msg("user", "1234")]
    job = router.describe({"messages": chat}, cfg, est)
    assert not job.long
    assert job.tokens == router.describe({"messages": chat}, cfg).tokens
    chat[-1]["content"] += "5"
    assert router.describe({"messages": chat}, cfg, est).long


def test_identity_namespace_and_sampling(router):
    est = router.PrefixEstimator(20)
    body = {"messages": [msg("user", "x\ny")], "model": "A", "cache_salt": "1"}
    fresh, keys = est.estimate(body, 3)
    est.remember(keys)
    assert fresh == 3
    assert est.estimate(dict(body, stream=False, temperature=0.9), 3)[0] == 0
    for change in [
        {"model": "B"},
        {"cache_salt": "2"},
        {"messages": [msg("assistant", "x\ny")]},
        {"messages": [dict(body["messages"][0], name="A")]},
        {"chat_template_kwargs": {}},
        {"tools": []},
        {"unknown_prompt_extension": True},
    ]:
        assert est.estimate(dict(body, **change), 3)[0] == 3


def test_bounded_state_and_tail(router):
    est = router.PrefixEstimator(2)
    for s in "ABC":
        est.remember(est.estimate({"messages": [msg("user", s)]}, 1)[1])
    assert len(est.seen) == 2 and all(len(k) == 16 for k in est.seen)
    assert est.estimate({"messages": [msg("user", "A")]}, 1)[0] == 1
    est = router.PrefixEstimator(1000)
    body = {"messages": [msg("user", "u")] * 70}
    _, keys = est.estimate(body, 70)
    assert len(keys) == 64
    est.remember(keys)
    assert est.estimate(body, 70)[0] == 6


def test_fallback(router):
    cfg = router.options(["--long-chars", "3", "--prefix-cache-entries", "10"])
    est = router.PrefixEstimator(4)
    assert router.describe({"prompt": [9]}, cfg, est).long
    assert router.Scheduler(router.options([])).estimator is None
    cfg.backends["other"] = "http://localhost:8002"
    assert router.Scheduler(cfg).estimator is None


@pytest.mark.parametrize("stream", [False, True])
def test_http_commit(router, stream):
    async def exercise():
        calls = []

        async def handle(request):
            raw = await request.read()
            calls.append(raw)
            if len(calls) == 1:
                return web.Response(status=503)
            if stream:
                return web.Response(
                    body=b"data: [DONE]\n\n", content_type="text/event-stream"
                )
            return web.json_response({"choices": []})

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", handle)
        async with TestServer(upstream) as engine:
            cfg = router.options(
                [
                    "--backends",
                    f"tp2={engine.make_url('/')}",
                    "--prefix-cache-entries",
                    "8",
                ]
            )
            app = router.create_app(cfg)
            est = app[router.SCHED].estimator
            async with TestServer(app) as proxy, aiohttp.ClientSession() as client:
                url = proxy.make_url("/v1/chat/completions")
                raw = (
                    b'{"messages":[{"role":"user","content":"abc"}],"stream":'
                    + (b"true" if stream else b"false")
                    + b"}"
                )
                for status in (503, 200):
                    async with client.post(url, data=raw) as resp:
                        assert resp.status == status
                        await resp.read()
                    await asyncio.sleep(0.01)
                    assert len(est.seen) == int(status == 200)
                assert calls == [raw, raw]

    asyncio.run(exercise())
