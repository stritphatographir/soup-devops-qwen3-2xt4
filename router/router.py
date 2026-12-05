"""Async HTTP admission controller and streaming proxy for vLLM."""

import argparse
import asyncio
import bisect
import hashlib
import itertools
import json
import math
import os
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)

    def flag(name, default, **kwargs):
        env = name.upper().replace("-", "_")
        p.add_argument("--" + name, default=os.getenv(env, default), **kwargs)

    flag("host", "0.0.0.0")
    flag("port", 8000, type=int)
    flag("backends", "tp2=http://127.0.0.1:8001")
    flag("policy", "least", choices=("least", "prefix", "single", "adaptive"))
    flag("queue-order", "sjf", choices=("sjf", "fifo"))
    flag("long-chars", 8000, type=int)
    flag("prefix-cache-entries", 0, type=int)
    flag("long-prefills", 2, type=int)
    flag("long-mode", "first", choices=("first", "done", "group"))
    flag("max-inflight", 1024, type=int)
    flag("queue-max", -1, type=int)
    flag("prefix-skew", 2, type=int)
    flag("adaptive-threshold", 1, type=int)
    flag("latency-group", "")
    flag("throughput-group", "")
    flag("connect-timeout", 5, type=float)
    args = p.parse_args(argv)
    if args.policy not in ("least", "prefix", "single", "adaptive") or args.queue_order not in ("sjf", "fifo"):
        p.error("invalid policy or queue order")
    if min(args.long_chars, args.prefix_cache_entries, args.long_prefills, args.max_inflight, args.adaptive_threshold) < 0:
        p.error("thresholds and concurrency limits must be non-negative")
    if min(args.queue_max, args.prefix_skew) < -1 or not 0 <= args.port <= 65535:
        p.error("invalid queue limit, prefix skew or port")
    if not math.isfinite(args.connect_timeout) or args.connect_timeout <= 0:
        p.error("connect timeout must be positive and finite")
    endpoints = {}
    for item in args.backends.split(","):
        label, _, url = item.strip().partition("=")
        url = url.rstrip("/")
        parts = urlsplit(url)
        if (not label or label in endpoints or parts.scheme not in ("http", "https")
                or not parts.hostname or parts.query or parts.fragment):
            p.error("backends must be comma-separated unique label=http(s)://host[:port] entries")
        endpoints[label] = url
    args.backends = endpoints
    args.latency_group = args.latency_group.split(",") if args.latency_group else []
    args.throughput_group = args.throughput_group.split(",") if args.throughput_group else []
    if args.policy == "adaptive":
        low, high = set(args.latency_group), set(args.throughput_group)
        if not low or not high or low & high or low | high != set(endpoints):
            p.error("adaptive groups must be nonempty, disjoint and cover all backend labels")
    return args


def content_length(content):
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p["text"]) for p in content
                   if isinstance(p, dict) and isinstance(p.get("text"), str))
    return 0


def prompt_size(prompt):
    if isinstance(prompt, str):
        return len(prompt)
    if isinstance(prompt, list):
        if prompt and isinstance(prompt[0], int):
            return math.ceil(len(prompt) * 3.5)
        return sum(prompt_size(item) for item in prompt)
    return 0


class PrefixEstimator:
    """Hint about prompt work at one engine. Store only completed prompt prefixes."""

    MAX_MESSAGES = 64
    # Unknown prompt-shaping extensions use the original full-size estimate.
    # Sampling and transport fields have no bearing on a prefix match.
    SCOPE = ("model", "chat_template_kwargs", "chat_template", "cache_salt",
             "tools", "tool_choice", "documents", "add_generation_prompt",
             "continue_final_message", "add_special_tokens", "lora_request")
    ALLOWED = set(SCOPE) | {
        "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p",
        "top_k", "min_p", "seed", "stop", "ignore_eos", "stream", "stream_options",
        "presence_penalty", "frequency_penalty", "repetition_penalty", "n", "priority",
    }

    def __init__(self, capacity):
        self.capacity = capacity
        self.seen = OrderedDict()

    def estimate(self, body, total):
        if body.keys() - self.ALLOWED:
            return total, ()
        # Frame each JSON value with a newline. JSON escapes embedded newlines.
        def encoded(value):
            return json.dumps(value, sort_keys=True, ensure_ascii=True,
                              separators=(",", ":")).encode("ascii")

        context = {k: body[k] for k in self.SCOPE if k in body}
        digest = hashlib.blake2b(encoded(context), digest_size=16)
        keys = []
        counted = cached = 0
        for msg in body["messages"][:self.MAX_MESSAGES]:
            if not isinstance(msg, dict):
                break
            digest.update(b"\n")
            digest.update(encoded(msg))
            counted += content_length(msg.get("content"))
            key = digest.digest()
            keys.append(key)
            if key in self.seen:
                cached = counted
                self.seen.move_to_end(key)
        return total - cached, tuple(keys)

    def remember(self, keys):
        for key in keys:
            self.seen[key] = None
            self.seen.move_to_end(key)
            if len(self.seen) > self.capacity:
                self.seen.popitem(last=False)


@dataclass
class Job:
    tokens: int
    output: int
    long: bool
    preferred: str | None
    prefixes: tuple = ()


def describe(body, cfg, estimator=None):
    messages = body.get("messages")
    system = user = None
    if isinstance(messages, list):
        chars = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            chars += content_length(content)
            if system is None and msg.get("role") == "system":
                system = content
            if user is None and msg.get("role") == "user":
                user = content
    else:
        user = body.get("prompt", "")
        chars = prompt_size(user)
    preferred = None
    if cfg.policy == "prefix":
        prefix = hashlib.blake2b(json.dumps([system, user], sort_keys=True).encode(), digest_size=16)
        # Rendezvous hashing keeps assignments stable when labels are reordered.
        def rank(label):
            h = prefix.copy()
            h.update(label.encode())
            return h.digest()

        preferred = max(cfg.backends, key=rank)
    output = body.get("max_tokens", body.get("max_completion_tokens", 16))
    output = max(1, output) if type(output) is int else 16
    fresh, prefixes = chars, ()
    if estimator is not None and isinstance(messages, list):
        fresh, prefixes = estimator.estimate(body, chars)
    return Job(math.ceil(chars / 3.5), output,
               bool(cfg.long_chars and cfg.long_prefills and fresh >= cfg.long_chars),
               preferred, prefixes)


@dataclass
class Backend:
    label: str
    url: str
    inflight: int = 0
    prefills: int = 0
    remaining: int = 0
    attempts: int = 0
    group_open: bool = True


@dataclass
class Lease:
    backend: Backend
    prefill: bool
    remaining: int
    output: int

    completed: bool = False

    def decoded(self, events):
        # SSE records approximate output tokens. Keep a unit of work until EOF.
        remaining = max(1, min(self.output, self.remaining) - events)
        self.backend.remaining -= self.remaining - remaining
        self.remaining = remaining


@dataclass(order=True)
class Ticket:
    priority: int
    seq: int
    job: Job = field(compare=False)
    exclude: str | None = field(compare=False)
    ready: asyncio.Future = field(compare=False)


class Scheduler:
    """All state transitions are synchronous on one event loop."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.estimator = (PrefixEstimator(cfg.prefix_cache_entries)
                          if cfg.prefix_cache_entries and cfg.long_chars and cfg.long_prefills
                          and len(cfg.backends) == 1 else None)
        self.backends = {name: Backend(name, url) for name, url in cfg.backends.items()}
        self.queue = []
        self.sequence = itertools.count()
        self.admitted = self.rejected = self.retries = self.failed = 0
        self.latencies = deque(maxlen=4096)

    def choose(self, job, exclude):
        cfg = self.cfg
        pool = list(self.backends.values())
        if cfg.policy == "single":
            pool = [next((b for b in pool if b.label != exclude), pool[0])]
        elif cfg.policy == "adaptive":
            total = sum(b.inflight for b in pool)
            group = cfg.latency_group if total <= cfg.adaptive_threshold else cfg.throughput_group
            selected = [self.backends[label] for label in group if label != exclude]
            if selected:
                pool = selected
        eligible = [b for b in pool if b.label != exclude
                    and (not cfg.max_inflight or b.inflight < cfg.max_inflight)
                    and (not job.long or (b.prefills < cfg.long_prefills
                                          and (cfg.long_mode != "group" or b.group_open)))]
        if not eligible:
            return None
        if job.preferred:
            least = min(eligible, key=lambda b: (b.inflight, b.remaining))
            sticky = self.backends[job.preferred]
            if sticky in eligible and (cfg.prefix_skew < 0 or sticky.inflight <= least.inflight + cfg.prefix_skew):
                return sticky
            return least
        return min(eligible, key=lambda b: (b.remaining, b.inflight))

    def grant(self, backend, job, exclude):
        cost = job.tokens + job.output
        backend.inflight += 1
        backend.prefills += job.long
        if self.cfg.long_mode == "group" and backend.prefills >= self.cfg.long_prefills:
            backend.group_open = False
        backend.remaining += cost
        backend.attempts += 1
        self.admitted += exclude is None
        return Lease(backend, job.long, cost, job.output)

    def dispatch(self):
        # Skip blocked long jobs so a short request can use a free decode slot.
        pending = []
        for ticket in self.queue:
            if ticket.ready.cancelled():
                continue
            backend = self.choose(ticket.job, ticket.exclude)
            if backend:
                ticket.ready.set_result(self.grant(backend, ticket.job, ticket.exclude))
            else:
                pending.append(ticket)
        granted_or_cancelled = len(pending) < len(self.queue)
        self.queue = pending
        # A grant can move adaptive traffic to the other group. Revisit older
        # blocked tickets in that group before allowing a new arrival to pass.
        if pending and granted_or_cancelled and self.cfg.policy == "adaptive":
            self.dispatch()

    async def acquire(self, job, exclude=None):
        backend = self.choose(job, exclude)
        if backend:
            lease = self.grant(backend, job, exclude)
            if self.queue and self.cfg.policy == "adaptive":
                self.dispatch()
            return lease
        if exclude is None and 0 <= self.cfg.queue_max <= len(self.queue):
            self.rejected += 1
            raise web.HTTPTooManyRequests(headers={"Retry-After": "1"}, text="router queue full")
        priority = job.tokens + job.output if self.cfg.queue_order == "sjf" else 0
        ticket = Ticket(priority, next(self.sequence), job, exclude, asyncio.get_running_loop().create_future())
        bisect.insort(self.queue, ticket)
        try:
            return await ticket.ready
        except asyncio.CancelledError:
            # The peer can disconnect after grant but before this task resumes.
            if not ticket.ready.cancelled():
                self.release(ticket.ready.result())
            elif ticket in self.queue:
                self.queue.remove(ticket)
            raise

    def first_content(self, lease):
        if self.cfg.long_mode != "first" or not lease.prefill:
            return
        lease.prefill = False
        lease.backend.prefills -= 1
        if self.queue:
            self.dispatch()

    def release(self, lease):
        b = lease.backend
        b.inflight -= 1
        b.prefills -= lease.prefill
        if b.prefills == 0:
            b.group_open = True
        b.remaining -= lease.remaining
        if self.queue:
            self.dispatch()

    def stats(self):
        lat = sorted(self.latencies)
        return {"backends": {name: {"inflight": b.inflight, "long_prefills": b.prefills,
                                    "estimated_remaining_tokens": b.remaining, "attempts": b.attempts}
                             for name, b in self.backends.items()},
                "queue_length": len(self.queue), "admitted": self.admitted, "429s": self.rejected,
                "retries": self.retries, "upstream_failures": self.failed,
                "latency_seconds": {"count": len(lat),
                                    "p50": lat[(len(lat)-1)//2] if lat else None,
                                    "p95": lat[math.ceil(len(lat)*0.95)-1] if lat else None}}


class FirstContent:
    """Inspect complete vLLM data lines only until a long stream emits text."""

    def __init__(self):
        self.partial = bytearray()

    def feed(self, block):
        start = 0
        while (end := block.find(b"\n", start)) >= 0:
            line = block[start:end]
            start = end + 1
            if self.partial:
                self.partial.extend(line)
                line = self.partial
                self.partial = bytearray()
            if line.startswith(b"data:"):
                try:
                    choices = json.loads(line[5:]).get("choices") or []
                    if any(c.get("text") or (c.get("delta") or {}).get("content") for c in choices):
                        return True
                except (ValueError, AttributeError, TypeError):
                    pass
        self.partial.extend(block[start:])
        return False


SCHED = web.AppKey("scheduler", Scheduler)
SESSION = web.AppKey("session", aiohttp.ClientSession)
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
       "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade"}


def headers(source, omit):
    excluded = HOP | omit
    for value in source.getall("Connection", []):
        excluded.update(part.strip().lower() for part in value.split(","))
    return [(k, v) for k, v in source.items() if k.lower() not in excluded]


class UpstreamFailure(Exception):
    pass


async def relay(request, backend, raw, lease=None):
    session = request.app[SESSION]
    scheduler = request.app[SCHED]
    outgoing = headers(request.headers, {"host", "expect", "content-length", "content-encoding", "accept-encoding"})
    outgoing.append(("Accept-Encoding", "identity"))
    committed = False
    try:
        async with session.request(request.method, backend.url + request.raw_path, data=raw,
                                   headers=outgoing, allow_redirects=False) as upstream:
            # Both aiohttp server and client decode content encodings by default.
            copied = headers(upstream.headers, {"content-encoding", "content-length"})
            if upstream.content_type != "text/event-stream":
                body = await upstream.read()
                if lease:
                    lease.completed = upstream.status == 200
                return web.Response(status=upstream.status, headers=copied, body=body)

            downstream = web.StreamResponse(status=upstream.status, headers=copied)
            detector = FirstContent() if lease and lease.prefill else None
            weighted = lease and len(scheduler.backends) > 1 and scheduler.cfg.policy != "single"
            # Read the first body bytes before committing even the HTTP headers.
            async for block in upstream.content.iter_any():
                if detector and detector.feed(block):
                    scheduler.first_content(lease)
                    detector = None
                if weighted:
                    events = block.count(b"data:")
                    if events and not detector:
                        lease.decoded(events)
                if not committed:
                    committed = True
                    await downstream.prepare(request)
                await downstream.write(block)
            if not committed:
                # An empty 200 SSE response is unusable, even with a clean EOF.
                if upstream.status == 200:
                    raise UpstreamFailure("empty event stream")
                committed = True
                await downstream.prepare(request)
            await downstream.write_eof()
            if lease:
                lease.completed = upstream.status == 200
            return downstream
    except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as exc:
        if committed:
            # Do not write a clean terminating chunk for a truncated generation.
            if request.transport:
                request.transport.abort()
            scheduler.failed += 1
            return downstream
        raise UpstreamFailure(str(exc)) from exc


async def completion(request):
    started = time.monotonic()
    raw = await request.read()
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError()
        scheduler = request.app[SCHED]
        job = describe(obj, scheduler.cfg, scheduler.estimator)
    except (ValueError, RecursionError):
        raise web.HTTPBadRequest(text="expected a JSON object")
    del obj
    exclude = None
    while True:
        lease = await scheduler.acquire(job, exclude)
        try:
            response = await relay(request, lease.backend, raw, lease)
            if scheduler.estimator is not None and lease.completed:
                scheduler.estimator.remember(job.prefixes)
            scheduler.latencies.append(time.monotonic() - started)
            return response
        except UpstreamFailure as exc:
            scheduler.failed += 1
            if exclude is not None or len(scheduler.backends) == 1:
                raise web.HTTPBadGateway(text="backend unavailable") from exc
            scheduler.retries += 1
            exclude = lease.backend.label
        finally:
            scheduler.release(lease)


async def models(request):
    for backend in list(request.app[SCHED].backends.values())[:2]:
        try:
            return await relay(request, backend, None)
        except UpstreamFailure:
            continue
    raise web.HTTPBadGateway(text="backend unavailable")


async def health(request):
    async def probe(backend):
        try:
            async with request.app[SESSION].get(backend.url + "/health", allow_redirects=False,
                                                timeout=aiohttp.ClientTimeout(total=3)) as r:
                return 200 <= r.status < 300
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
            return False

    backends = request.app[SCHED].backends
    checks = dict(zip(backends, await asyncio.gather(*(probe(b) for b in backends.values()))))
    return web.json_response(checks, status=200 if all(checks.values()) else 503)


async def stats(request):
    return web.json_response(request.app[SCHED].stats())


def create_app(cfg):
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app[SCHED] = Scheduler(cfg)

    async def session_ctx(app):
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True),
                                         cookie_jar=aiohttp.DummyCookieJar(),
                                         timeout=aiohttp.ClientTimeout(total=None, sock_connect=cfg.connect_timeout)) as session:
            app[SESSION] = session
            yield

    app.cleanup_ctx.append(session_ctx)
    app.router.add_post("/v1/chat/completions", completion)
    app.router.add_post("/v1/completions", completion)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/health", health)
    app.router.add_get("/router/stats", stats)
    return app


if __name__ == "__main__":
    config = options()
    web.run_app(create_app(config), host=config.host, port=config.port, access_log=None,
                handler_cancellation=True)
