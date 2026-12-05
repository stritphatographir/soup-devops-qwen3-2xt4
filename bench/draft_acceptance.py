"""Summarize vLLM draft-token counts inside each official load interval."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median

from gpu_util import intervals


METRIC = re.compile(
    r"\bINFO (\d\d-\d\d \d\d:\d\d:\d\d) .*?SpecDecoding metrics: "
    r"Mean acceptance length: ([0-9.]+), .*?Accepted: (\d+) tokens, Drafted: (\d+) tokens"
)


def summarize(directory):
    spans = intervals(directory)
    start = min(begin for begin, end in spans.values())
    anchor = datetime.fromtimestamp(start, timezone.utc)
    samples = {scenario: [] for scenario in spans}
    previous = None
    for line in (directory / "engine.log").read_text().splitlines():
        match = METRIC.search(line)
        if not match:
            continue
        clock, length, accepted, proposed = match.groups()
        year = anchor.year
        month = int(clock[:2])
        if abs(month - anchor.month) > 6:
            year += 1 if month < anchor.month else -1
        stamp = datetime.strptime(f"{year}-{clock}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        timestamp = stamp.timestamp()
        if previous is not None:
            for name, (begin, end) in spans.items():
                # Each count covers the preceding log interval. The timestamps
                # have whole-second precision. Drop the two boundary intervals.
                if begin <= previous < timestamp and timestamp + 1 <= end:
                    samples[name].append((int(accepted), int(proposed), float(length)))
        previous = timestamp
    result = {}
    for name, items in samples.items():
        accepted = sum(a for a, p, n in items)
        proposed = sum(p for a, p, n in items)
        result[name] = {
            "intervals": len(items), "accepted": accepted, "proposed": proposed,
            "accepted_percent": round(100 * accepted / proposed, 2) if proposed else None,
            "median_interval_mean_length": median(n for a, p, n in items) if items else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_directory), indent=2))
