"""Small deterministic vLLM stand-in. Delays use seconds."""

import argparse
import asyncio
import json

from aiohttp import web


def record(obj):
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\r\n\r\n"


ROLE = record({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
CHAT = record({"choices": [{"index": 0, "delta": {"content": "x"}}]})
TEXT = record({"choices": [{"index": 0, "text": "x"}]})
DONE = b"data: [DONE]\r\n\r\n"


def usage(n):
    return {"completion_tokens": n, "prompt_tokens": 1, "total_tokens": n + 1}


class FakeBackend:
    def __init__(self, label="fake", prefill_per_char=0, token_delay=0, trace=True):
        self.label = label
        self.prefill_per_char = prefill_per_char
        self.token_delay = token_delay
        self.trace = trace
        self.received = []
        self.ready = True
        self.fault = None
        self.before_content = None
        self.after_content = None
        self.cancelled = asyncio.Event()

    def app(self):
        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.complete)
        app.router.add_post("/v1/completions", self.complete)
        return app

    async def health(self, request):
        return web.Response(status=200 if self.ready else 503)

    async def models(self, request):
        return web.json_response({"data": [{"id": "qwen3-8b", "object": "model"}]})

    async def complete(self, request):
        raw = await request.read()
        body = json.loads(raw)
        if self.trace:
            self.received.append(raw)
        n = body.get("max_tokens", 1)
        chat = "messages" in body
        chars = sum(len(m["content"]) for m in body["messages"]) if chat else len(body["prompt"])
        delay = self.prefill_per_char * chars
        try:
            if self.fault == "headers":
                request.transport.abort()
                return web.Response()
            if body.get("stream"):
                r = web.StreamResponse(headers={"Content-Type": "text/event-stream", "X-Backend": self.label})
                await r.prepare(request)
                if self.fault == "first_byte":
                    request.transport.abort()
                    return r
                if chat:
                    await r.write(ROLE)
                if self.fault == "midstream":
                    await r.write(CHAT if chat else TEXT)
                    await asyncio.sleep(0.03)
                    request.transport.abort()
                    return r
            if self.before_content:
                await self.before_content.wait()
            if delay:
                await asyncio.sleep(delay)
            if not body.get("stream"):
                if self.token_delay:
                    await asyncio.sleep(self.token_delay * n)
                answer = {"message": {"content": "x" * n}} if chat else {"text": "x" * n}
                return web.json_response({"model": body["model"], "choices": [answer], "usage": usage(n)},
                                         headers={"X-Backend": self.label})
            for i in range(n):
                await r.write(CHAT if chat else TEXT)
                if i == 0 and self.after_content:
                    await self.after_content.wait()
                if self.token_delay:
                    await asyncio.sleep(self.token_delay)
            if body.get("stream_options", {}).get("include_usage"):
                await r.write(record({"choices": [], "usage": usage(n)}))
            await r.write(DONE)
            await r.write_eof()
            return r
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--prefill-per-char", type=float, default=0)
    p.add_argument("--token-delay", type=float, default=0)
    args = p.parse_args()
    fake = FakeBackend(prefill_per_char=args.prefill_per_char, token_delay=args.token_delay, trace=False)
    web.run_app(fake.app(), host="127.0.0.1", port=args.port, handler_cancellation=True, access_log=None)
