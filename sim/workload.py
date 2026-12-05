"""Compact lengths and stable message IDs for the contest's pinned public prompt pools."""

import argparse
import ast
import hashlib
import json
import random
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "kit/contest.json").read_text())
# Read the literal without importing aiohttp for CPU-only simulations.
SYS = next(
    ast.literal_eval(s.value)
    for s in ast.parse((ROOT / "kit/loadgen.py").read_text()).body
    if isinstance(s, ast.Assign)
    and isinstance(s.targets[0], ast.Name)
    and s.targets[0].id == "SYS_PROMPT"
)


def prepare(directory):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    directory.mkdir(parents=True, exist_ok=True)
    urls = {
        k
        + ".parquet": f"https://huggingface.co/datasets/{d['repo']}/resolve/{d['revision']}/{d['file']}?download=true"
        for k, d in CFG["data"].items()
    }
    urls["tokenizer.json"] = (
        "https://huggingface.co/Qwen/Qwen3-8B/resolve/b968826d9c46dd6066d109eabc6255188de91218/tokenizer.json?download=true"
    )
    for name, url in urls.items():
        path = directory / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    rows = pq.read_table(
        directory / "ultrachat.parquet", columns=["messages"]
    ).to_pylist()
    ids, dialogs = {}, []
    for row in rows:
        turns = [m["content"] for m in row["messages"] if m["role"] == "user"]
        if turns and all(len(t) < 4000 for t in turns):
            dialogs.append([ids.setdefault(t, len(ids)) for t in turns])
    strings = list(ids)
    lens = []
    for i in range(0, len(strings), 1024):
        lens.extend(
            len(e.ids)
            for e in tok.encode_batch(strings[i : i + 1024], add_special_tokens=False)
        )
    firsts = [d[0] for d in dialogs[:8000]]
    docs = []
    for row in pq.read_table(
        directory / "govreport.parquet", columns=["report"]
    ).to_pylist()[:400]:
        tokens = tok.encode(row["report"], add_special_tokens=False).ids[:4100]
        if len(tokens) >= 3000:
            docs.append(tokens)
    doc_chars, requests = [], random.Random(3)
    for _ in range(64):
        n = requests.randint(3000, 4000)
        doc = tok.decode(requests.choice(docs)[:n], skip_special_tokens=False)
        doc_chars.append(
            len("Summarize the following document in a few words.\n\n" + doc)
        )
        requests.randint(30, 80)
    pool = {
        "dialogs": dialogs,
        "chars": list(map(len, strings)),
        "tokens": lens,
        "short": [i for i in firsts if 20 <= lens[i] <= 1500],
        "s3": [i for i in firsts if 200 <= lens[i] <= 500],
        "doc_chars": doc_chars,
        "system_tokens": len(tok.encode(SYS).ids),
        "tokenizer_sha256": hashlib.sha256(
            (directory / "tokenizer.json").read_bytes()
        ).hexdigest(),
    }
    (directory / "pools.json").write_text(json.dumps(pool, separators=(",", ":")))
    print(
        "dialogs, short, s3, docs:",
        len(dialogs),
        len(pool["short"]),
        len(pool["s3"]),
        len(docs),
    )


class Client:
    def __init__(self, sc, rng, pool):
        self.sc, self.rng, self.pool = sc, rng, pool
        self.dialog, self.history_tokens, self.history_chars = [], 0, 0
        self.last_answer_chars = self.last_answer_tokens = 0

    def next(self):
        p, r = self.pool, self.rng
        if self.sc == "S4":
            shared = r.random() < 0.7
            uid = r.choice(p["short"] if shared else p["s3"])
            want = r.randint(100, 400) if shared else r.randint(256, 512)
            return uid, want, shared, 0, 0, 0
        if self.history_tokens > 1400 or not self.dialog:
            self.history_chars = self.history_tokens = 0
            self.last_answer_chars = self.last_answer_tokens = 0
            self.dialog = list(r.choice(p["dialogs"]))
        uid = self.dialog.pop(0)
        return (
            uid,
            r.randint(100, 400),
            True,
            self.history_chars,
            self.last_answer_chars,
            self.last_answer_tokens,
        )

    def finish(self, uid, want, answer_chars):
        if self.sc == "S1":
            n = self.pool["chars"][uid]
            self.history_tokens += n // 4 + want
            self.history_chars += n + answer_chars
            self.last_answer_chars, self.last_answer_tokens = answer_chars, want


def clients(sc, seed, pool):
    outer = random.Random(seed + 4)
    return [
        Client(
            sc,
            random.Random(seed * 1000 + i if sc == "S1" else outer.random() + i),
            pool,
        )
        for i in range(CFG["s1_clients" if sc == "S1" else "s4_peak_clients"])
    ]


def active(t, win, peak=64):
    x = t / win
    return int(peak * (2 * x if x < 0.5 else 2 * (1 - x))) if 0 <= x <= 1 else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    prepare(ap.parse_args().directory)
