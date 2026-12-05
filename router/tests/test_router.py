import asyncio
import json
import sys
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router
from fake_backend import CHAT, DONE, ROLE, TEXT, FakeBackend, record, usage

pytestmark = pytest.mark.asyncio
PATH = "/v1/chat/completions"


@asynccontextmanager
async def cluster(*fakes, flags=()):
    async with AsyncExitStack() as stack:
        urls = []
        for fake in fakes:
            server = await stack.enter_async_context(TestServer(fake.app(), handler_cancellation=True))
            urls.append(f"{fake.label}={server.make_url('/')}")
        cfg = router.options(["--backends", ",".join(urls), *flags])
        app = router.create_app(cfg)
        server = await stack.enter_async_context(TestServer(app, handler_cancellation=True))
        client = await stack.enter_async_context(aiohttp.ClientSession(base_url=str(server.make_url("/")),
                                                                      timeout=aiohttp.ClientTimeout(total=5)))
        yield client, app[router.SCHED]


def body(prompt, n=3, stream=True):
    return {"model": "qwen3-8b", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
            "stream": stream, "stream_options": {"include_usage": True}, "max_tokens": n}


async def wait_until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.002)


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("stream", [True, False])
async def test_passthrough(chat, stream):
    fake = FakeBackend()
    async with cluster(fake, flags=("--long-chars", "1")) as (client, _):
        data = body("snow ☃", stream=stream)
        if not chat:
            data["prompt"] = data.pop("messages")[0]["content"]
        # Use whitespace and a literal Unicode character to detect JSON rewriting.
        raw = json.dumps(data, ensure_ascii=False, indent=2).encode()
        async with client.post(PATH if chat else "/v1/completions", data=raw,
                               headers={"Content-Type": "application/json"}) as r:
            assert r.status == 200 and r.headers["X-Backend"] == "fake"
            if stream:
                expected = (ROLE if chat else b"") + (CHAT if chat else TEXT) * 3
                assert await r.read() == expected + record({"choices": [], "usage": usage(3)}) + DONE
            else:
                response = await r.json()
                assert response["model"] == "qwen3-8b"
                assert response["usage"]["completion_tokens"] == 3
                choice = response["choices"][0]
                assert (choice["message"]["content"] if chat else choice["text"]) == "xxx"
        assert fake.received == [raw]


@pytest.mark.parametrize("order", ["sjf", "fifo"])
async def test_queue_order_and_prefill_release(order):
    fake = FakeBackend()
    fake.before_content = asyncio.Event()
    fake.after_content = asyncio.Event()
    async with cluster(fake, flags=("--long-chars", "3", "--long-prefills", "1", "--queue-order", order)) as (c, s):
        # Role-only chunk reaches the client while prefill remains occupied.
        first = await c.post(PATH, json=body("one"))
        assert await first.content.readexactly(len(ROLE)) == ROLE
        names = ["large", "small", "other"]
        tasks = []
        for i, name in enumerate(names):
            tasks.append(asyncio.create_task(c.post(PATH, json=body(name, n=20 if i == 0 else 1))))
            await wait_until(lambda: len(s.queue) == i + 1)
        assert len(fake.received) == 1
        fake.before_content.set()
        await wait_until(lambda: len(fake.received) == 4)
        assert s.backends["fake"].inflight == 4
        fake.after_content.set()
        for response in [first, *await asyncio.gather(*tasks)]:
            await response.read()
        admitted = [json.loads(raw)["messages"][0]["content"] for raw in fake.received[1:]]
        assert admitted == (["small", "other", "large"] if order == "sjf" else names)


async def test_backpressure_and_stats():
    fake = FakeBackend()
    fake.before_content = asyncio.Event()
    async with cluster(fake, flags=("--max-inflight", "1", "--queue-max", "1")) as (c, s):
        one = asyncio.create_task(c.post(PATH, json=body("first", stream=False)))
        await wait_until(lambda: bool(fake.received))
        two = asyncio.create_task(c.post(PATH, json=body("next")))
        await wait_until(lambda: len(s.queue) == 1)
        async with c.post(PATH, json=body("reject")) as response:
            assert response.status == 429 and response.headers["Retry-After"] == "1"
        async with c.get("/router/stats") as response:
            stats = await response.json()
        assert stats["admitted"] == stats["429s"] == stats["queue_length"] == 1
        assert stats["backends"]["fake"]["inflight"] == 1
        fake.before_content.set()
        for response in await asyncio.gather(one, two):
            await response.read()
        assert s.stats()["latency_seconds"]["count"] == 2


async def test_prefix_stickiness_and_fallback():
    a, b = FakeBackend("a"), FakeBackend("b")
    async with cluster(a, b, flags=("--policy", "prefix", "--prefix-skew", "0")) as (c, _):
        req = body("first")
        req["messages"].insert(0, {"role": "system", "content": "system"})
        async with c.post(PATH, json=req) as r:
            sticky = r.headers["X-Backend"]
            await r.read()
        req["messages"].extend([{"role": "assistant", "content": "answer"}, {"role": "user", "content": "next"}])
        busy = a if sticky == "a" else b
        busy.after_content = asyncio.Event()
        async with c.post(PATH, json=req) as r:
            assert r.headers["X-Backend"] == sticky
            async with c.post(PATH, json=req) as other:
                assert other.headers["X-Backend"] != sticky
                await other.read()
            busy.after_content.set()
            await r.read()


async def test_adaptive():
    a, b = FakeBackend("a"), FakeBackend("b")
    a.after_content = asyncio.Event()
    async with cluster(a, b, flags=("--policy", "adaptive", "--latency-group", "a", "--throughput-group", "b",
                                     "--adaptive-threshold", "1")) as (c, _):
        first = await c.post(PATH, json=body("one"))
        second = await c.post(PATH, json=body("two"))
        assert first.headers["X-Backend"] == second.headers["X-Backend"] == "a"
        async with c.post(PATH, json=body("three", stream=False)) as third:
            assert third.headers["X-Backend"] == "b"
        a.after_content.set()
        await asyncio.gather(first.read(), second.read())


@pytest.mark.parametrize("fault", ["headers", "first_byte"])
async def test_failover(fault):
    a, b = FakeBackend("a"), FakeBackend("b")
    a.fault = fault
    async with cluster(a, b, flags=("--policy", "single")) as (c, s):
        async with c.post(PATH, json=body("same")) as r:
            assert r.headers["X-Backend"] == "b" and (await r.read()).endswith(DONE)
        assert a.received == b.received
        assert s.admitted == s.retries == 1


async def test_broken_stream_aborts_without_replay():
    a, b = FakeBackend("a"), FakeBackend("b")
    a.fault = "midstream"
    async with cluster(a, b) as (c, s):
        async with c.post(PATH, json=body("sample")) as r:
            assert await r.content.readexactly(len(ROLE)) == ROLE
            with pytest.raises(aiohttp.ClientPayloadError):
                await r.read()
        assert s.retries == 0 and not b.received


async def test_disconnect_cancels_active_and_queued():
    fake = FakeBackend()
    fake.before_content = asyncio.Event()
    async with cluster(fake, flags=("--long-chars", "1", "--long-prefills", "1")) as (c, s):
        active = await c.post(PATH, json=body("hold"))
        queued = asyncio.create_task(c.post(PATH, json=body("waiting")))
        await wait_until(lambda: len(s.queue) == 1)
        queued.cancel()
        with suppress(asyncio.CancelledError):
            await queued
        await wait_until(lambda: not s.queue)
        active.close()
        await asyncio.wait_for(fake.cancelled.wait(), 2)
        await wait_until(lambda: s.backends["fake"].inflight == 0)
        assert len(fake.received) == 1 and s.backends["fake"].prefills == 0


async def test_health_and_models():
    a, b = FakeBackend("a"), FakeBackend("b")
    async with cluster(a, b) as (c, _):
        async with c.get("/v1/models") as r:
            assert (await r.json())["data"][0]["id"] == "qwen3-8b"
        async with c.get("/health") as r:
            assert r.status == 200 and await r.json() == {"a": True, "b": True}
        b.ready = False
        async with c.get("/health") as r:
            assert r.status == 503 and await r.json() == {"a": True, "b": False}


async def test_fragmented_first_content():
    wire = b": ping\r\n\r\n" + ROLE + CHAT
    detector = router.FirstContent()
    found = [i for i, byte in enumerate(wire) if detector.feed(bytes([byte]))]
    assert found == [len(wire) - 3]


async def test_long_nonstream_holds_prefill_and_short_prompt_bypasses():
    fake = FakeBackend()
    fake.before_content = asyncio.Event()
    async with cluster(fake, flags=("--long-chars", "5", "--long-prefills", "1")) as (c, s):
        first = asyncio.create_task(c.post(PATH, json=body("first", stream=False)))
        await wait_until(lambda: bool(fake.received))
        second = asyncio.create_task(c.post(PATH, json=body("second", stream=False)))
        await wait_until(lambda: len(s.queue) == 1)
        short = await c.post(PATH, json=body("ok"))
        assert [json.loads(raw)["messages"][0]["content"] for raw in fake.received] == ["first", "ok"]
        assert s.backends["fake"].prefills == 1
        fake.before_content.set()
        for r in [short, *await asyncio.gather(first, second)]:
            await r.read()
        assert s.backends["fake"].prefills == 0


async def test_least_weights_active_work_by_token_budget():
    a, b = FakeBackend("a"), FakeBackend("b")
    a.after_content = asyncio.Event()
    b.after_content = asyncio.Event()
    async with cluster(a, b) as (c, s):
        replies = []
        for n in (100, 4, 4, 4):
            replies.append(await c.post(PATH, json=body("short", n=n)))
        assert [r.headers["X-Backend"] for r in replies] == ["a", "b", "b", "b"]
        a.after_content.set()
        b.after_content.set()
        await asyncio.gather(*(r.read() for r in replies))
        assert all(b.remaining == 0 for b in s.backends.values())
