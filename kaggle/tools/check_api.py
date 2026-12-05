"""Check the Soup API after the contest quality and load runs."""

import argparse
from http.client import HTTPException
import json
from time import perf_counter
from urllib.request import Request, urlopen


MAX_TOKENS = 32
PROMPT = "Describe a quiet morning in a public garden in three sentences."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def open_response(base, path, timeout, body=None):
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "text/event-stream" if body["stream"] else "application/json"
    response = urlopen(Request(base + path, data=data, headers=headers), timeout=timeout)
    if response.status != 200:
        response.close()
        raise ValueError(f"expected HTTP 200, got HTTP {response.status}")
    return response


def json_object(data):
    obj = json.loads(data)
    require(isinstance(obj, dict), "expected a JSON object")
    return obj


def json_response(response):
    require(response.headers.get_content_type() == "application/json",
            "expected application/json")
    return json_object(response.read())


def token_usage(record):
    usage = record.get("usage")
    require(isinstance(usage, dict), "missing usage object")
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = usage.get(field)
        require(type(count) is int and count >= 0, f"invalid usage.{field}")
    require(usage["completion_tokens"] == MAX_TOKENS,
            f"expected {MAX_TOKENS} completion tokens, got {usage['completion_tokens']}")
    require(usage["total_tokens"] == usage["prompt_tokens"] + MAX_TOKENS,
            "usage.total_tokens does not match prompt and completion counts")
    return usage


def choices_of(record, model):
    require(record.get("model") == model, f"expected response model {model}")
    choices = record.get("choices")
    require(isinstance(choices, list), "expected a choices list")
    return choices


def choice_text(choices, chat, stream):
    require(len(choices) == 1 and isinstance(choices[0], dict), "expected one choice")
    choice = choices[0]
    if chat:
        field = "delta" if stream else "message"
        message = choice.get(field)
        require(isinstance(message, dict), f"expected choices[0].{field} object")
        value = message.get("content")
        if stream and value is None:
            return ""
    else:
        value = choice.get("text")
    require(isinstance(value, str), "expected choice text as a string")
    return value


def sse_events(response):
    # Read through each blank line so HTTP or SSE truncation fails the check.
    lines = []
    for raw_line in response:
        line = raw_line.rstrip(b"\r\n")
        if not line:
            if lines:
                yield b"\n".join(lines)
                lines.clear()
        elif line.startswith(b"data:"):
            lines.append(line[5:].removeprefix(b" "))
    require(not lines, "incomplete SSE event at end of response")


def check_stream(response, model, chat, started):
    require(response.headers.get_content_type() == "text/event-stream",
            "expected text/event-stream")
    first = last = None
    events = content_events = 0
    usage = None
    done = False
    for data in sse_events(response):
        received = perf_counter() - started
        require(not done, "received an SSE data event after [DONE]")
        events += 1
        if data == b"[DONE]":
            done = True
            continue
        require(usage is None, "received an SSE data event after the final usage record")
        record = json_object(data)
        choices = choices_of(record, model)
        if not choices:
            usage = token_usage(record)
        elif choice_text(choices, chat, stream=True):
            if first is None:
                first = received
            last = received
            content_events += 1
    require(done, "missing SSE [DONE] event")
    require(usage is not None, "missing final SSE usage record")
    require(content_events >= 2, f"expected multiple nonempty SSE events, got {content_events}")
    return {
        "usage": usage,
        "sse_events": events,
        "nonempty_sse_events": content_events,
        "first_nonempty_s": round(first, 6),
        "last_nonempty_s": round(last, 6),
        "done": done,
    }


def check_completion(base, path, model, timeout, chat, stream):
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
        "stream": stream,
    }
    if chat:
        body["messages"] = [{"role": "user", "content": PROMPT}]
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["prompt"] = PROMPT
    if stream:
        body["stream_options"] = {"include_usage": True}
    started = perf_counter()
    with open_response(base, path, timeout, body) as response:
        if stream:
            return check_stream(response, model, chat, started)
        record = json_response(response)
        choices = choices_of(record, model)
        require(choice_text(choices, chat, stream=False), "empty response text")
        return {"usage": token_usage(record)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    base = args.base.rstrip("/")
    report = {"model": args.model, "pass": False, "checks": {}}
    checks = report["checks"]
    step = "/health"
    try:
        with open_response(base, step, args.timeout) as response:
            response.read()
            checks[step] = response.status
        step = "/v1/models"
        with open_response(base, step, args.timeout) as response:
            models = json_response(response).get("data")
            require(isinstance(models, list), "expected a model list")
            require(any(isinstance(item, dict) and item.get("id") == args.model
                        for item in models), f"model {args.model} is missing from /v1/models")
            checks[step] = response.status
        for chat, path in ((True, "/v1/chat/completions"), (False, "/v1/completions")):
            for stream in (False, True):
                step = path + (" stream" if stream else " nonstream")
                checks[step] = check_completion(base, path, args.model, args.timeout, chat, stream)
        report["pass"] = True
    except (ValueError, OSError, HTTPException) as error:
        report["failure"] = {"check": step, "error": str(error)}
    print(json.dumps(report, separators=(",", ":")))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
