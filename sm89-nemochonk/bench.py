"""Use native Flare timings for serial, single-request decode measurements."""

import csv
import json
import sys
import urllib.request as http
from pathlib import Path

BASE = "http://127.0.0.1:8085"
FIELDS = "variant length task prompt cache predicted_n predicted_ms".split()
PROMPTS = dict(
    main="Write a 1500-word explanation of how a transformer uses cached keys and values.",
    code="Write a complete Python AVL tree class including insertion, deletion, traversal and unit tests.",
)


def collect(label):
    with http.urlopen(BASE + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)

    def send(length, task, n, probe=False):
        q = (
            "Archive 75351.\n"
            + " background science information." * (length // 4)
            + "\n"
            + PROMPTS[task]
        )
        d = dict(
            model=model,
            temperature=1,
            seed=12345,
            max_tokens=n,
            messages=[dict(role="user", content=q)],
        )
        if probe:
            d.update(logprobs=True, top_logprobs=3)
        req = http.Request(
            BASE + "/v1/chat/completions",
            json.dumps(d).encode(),
            {"Content-Type": "application/json"},
        )
        with http.urlopen(req, timeout=300) as response:
            r = json.load(response)
        t = r["timings"]
        if length >= 300000 and not probe:
            if t["predicted_n"] != n:
                raise ValueError("Output length differs from reference workload")
            writer.writerow(
                [
                    label,
                    length,
                    task,
                    r["usage"]["prompt_tokens"],
                    t["cache_n"],
                    t["predicted_n"],
                    t["predicted_ms"],
                ]
            )
            sys.stdout.flush()

    send(128, "main", 80)
    for length in (500000, 400000, 300000):
        send(length, "main", 640)
        send(length, "code", 384)
        if length == 500000:
            send(length, "main", 128, True)


def report(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for variant in dict.fromkeys(r["variant"] for r in rows):
        group = [r for r in rows if r["variant"] == variant]
        if len(group) != 6 or {(int(r["length"]), r["task"]) for r in group} != {
            (n, k) for n in (300000, 400000, 500000) for k in PROMPTS
        }:
            raise ValueError("Expected two tasks per length")
        for length in ("300000", "400000", "500000", "all"):
            sample = [r for r in group if length == "all" or length == r["length"]]
            rate = (
                1000
                * sum(int(r["predicted_n"]) - 1 for r in sample)
                / sum(float(r["predicted_ms"]) for r in sample)
            )
            print(variant, length, f"{rate:.2f} tok/s")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        collect(sys.argv[2])
    elif len(sys.argv) == 1:
        report(Path(__file__).parent / "evidence/decode.csv")
    elif len(sys.argv) == 3 and sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        sys.exit("usage: bench.py [run LABEL | report CSV]")
