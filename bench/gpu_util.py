"""Report mean T4 utilization inside each official load-generator interval."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean


SCENARIOS = ("S1", "S2", "S3", "S4")
EVENT = re.compile(r"^(?:== (S[1-4]): window |   (S[1-4]): \d+ requests,)")


def intervals(directory):
    marker = directory / "scenario_times.tsv"
    if marker.is_file():
        spans = {}
        for line in marker.read_text().splitlines():
            stamp, message = line.split("\t", 1)
            match = EVENT.match(message)
            if not match:
                raise ValueError(f"Unknown load event: {message}")
            start, end = match.groups()
            if start and start not in spans:
                spans[start] = [float(stamp)]
            elif end and len(spans.get(end, ())) == 1:
                spans[end].append(float(stamp))
            else:
                raise ValueError(f"Out-of-order load event: {message}")
    else:
        spans = json.loads((directory / "scenario_times.json").read_text())
    if set(spans) != set(SCENARIOS) or any(len(x) != 2 or x[1] <= x[0] for x in spans.values()):
        raise ValueError("Expected one complete interval for each of S1, S2, S3 and S4")
    return spans


def summarize(directory):
    spans = intervals(directory)
    values = {sc: [[], []] for sc in SCENARIOS}
    with (directory / "gpu.csv").open(newline="") as stream:
        for timestamp, gpu, utilization, _memory in csv.reader(stream, skipinitialspace=True):
            # nvidia-smi reports the Kaggle worker's local clock in UTC.
            instant = datetime.fromisoformat(timestamp.replace("/", "-")).replace(tzinfo=timezone.utc).timestamp()
            rank = int(gpu)
            percent = int(utilization.split()[0])
            if rank not in (0, 1) or not 0 <= percent <= 100:
                raise ValueError(f"Unexpected GPU sample: {gpu}, {utilization}")
            for sc, (start, end) in spans.items():
                if start <= instant <= end:
                    values[sc][rank].append(percent)
    result = {}
    for sc in SCENARIOS:
        cards = values[sc]
        if not all(cards):
            raise ValueError(f"Missing utilization samples for {sc}")
        averages = [mean(card) for card in cards]
        result[sc] = {"samples": [len(card) for card in cards],
                      "mean_percent": [round(a, 1) for a in averages]}
        if sc != "S3":
            result[sc]["both_at_least_50_percent"] = min(averages) >= 50
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=Path("."), type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
