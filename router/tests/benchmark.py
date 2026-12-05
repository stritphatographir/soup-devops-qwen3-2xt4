"""Linux loopback benchmark. Each server runs in a separate process."""

import asyncio
import multiprocessing as mp
import os
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router
from fake_backend import CHAT, DONE, ROLE, FakeBackend, record, usage

CLIENTS, TOKENS = 64, 400


def serve(pipe, upstream):
    async def run():
        if upstream:
            cfg = router.options(["--backends", "fake=" + upstream])
            app = router.create_app(cfg)
        else:
            app = FakeBackend(prefill_per_char=0.00001, token_delay=0.002, trace=False).app()
        runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            pipe.send(f"http://127.0.0.1:{runner.addresses[0][1]}")
            await asyncio.to_thread(pipe.recv)
        finally:
            await runner.cleanup()

    asyncio.run(run())


@contextmanager
def server(upstream=None):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=serve, args=(child, upstream))
    process.start()
    child.close()
    try:
        if not parent.poll(15):
            raise RuntimeError("server startup timed out")
        yield parent.recv(), process.pid
    finally:
        if process.is_alive():
            parent.send("stop")
            process.join(5)
        if process.is_alive():
            process.terminate()
        process.join()
        parent.close()


def cpu_seconds(pid):
    # utime + stime from /proc/<pid>/stat. comm can contain spaces.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


async def batch(client, url, clients, n):
    body = {"model": "qwen3-8b", "messages": [{"role": "user", "content": "hello"}],
            "stream": True, "stream_options": {"include_usage": True}, "max_tokens": n}
    expected = ROLE + CHAT * n + record({"choices": [], "usage": usage(n)}) + DONE

    async def stream():
        async with client.post(url + "/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            if await r.read() != expected:
                raise RuntimeError("incomplete or altered SSE response")

    started = time.monotonic()
    await asyncio.gather(*(stream() for _ in range(clients)))
    return time.monotonic() - started


async def main():
    with server() as (direct, _), server(direct) as (proxy, pid):
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as client:
            for url in (direct, proxy):
                await batch(client, url, CLIENTS, 5)
            direct_wall, proxy_wall, proxy_cpu = [], [], []
            for i in range(5):
                order = (direct, proxy) if i % 2 == 0 else (proxy, direct)
                for url in order:
                    start_cpu = cpu_seconds(pid)
                    wall = await batch(client, url, CLIENTS, TOKENS)
                    if url == proxy:
                        proxy_wall.append(wall)
                        proxy_cpu.append(cpu_seconds(pid) - start_cpu)
                    else:
                        direct_wall.append(wall)
    cpu = sum(proxy_cpu)
    tokens = CLIENTS * TOKENS
    print(f"{CLIENTS} concurrent streams x {TOKENS} tokens, {len(proxy_cpu)} rounds per path")
    print(f"median batch wall seconds: direct={statistics.median(direct_wall):.3f} "
          f"router={statistics.median(proxy_wall):.3f}")
    print(f"router process CPU: {cpu:.3f} s / {tokens * len(proxy_cpu)} tokens "
          f"= {cpu * 1e6 / (tokens * len(proxy_cpu)):.2f} us/token")


if __name__ == "__main__":
    asyncio.run(main())
