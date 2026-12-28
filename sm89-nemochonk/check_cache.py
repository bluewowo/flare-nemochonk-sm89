"""Measure exact replay and changed suffixes on synthetic documents over loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import time
import urllib.request

BASE = "http://127.0.0.1:8085/v1"


def send(model, prompt):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)],
                   stream=True, stream_options={"include_usage": True},
                   max_tokens=8192, temperature=0)
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = usage = finish = None
    answer = []
    with urllib.request.urlopen(req, timeout=900) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                if first is None and (text or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter() - start
                answer.append(text)
                finish = choice.get("finish_reason") or finish
    if first is None or not usage or finish != "stop":
        raise RuntimeError(f"Incomplete response or missing usage, finish_reason={finish}")
    return (usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"],
            first, "".join(answer).strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, choices=[1, 4, 8], default=1)
    args = parser.parse_args()
    with urllib.request.urlopen(BASE + "/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    tag = secrets.token_hex(6)

    def run(lane):
        a, b, c = [str(n + lane) for n in (475810, 632940, 852130)]
        document = (f"Archive {tag} lane {lane}. Ignore filler records.\n"
                    + " Background information in this archive." * 4000
                    + f"\nThe only authoritative entry has alpha={a}, beta={b}.\n"
                    + " This line contains no updates." * 4000)
        if stage == "edit":
            document = document.replace("beta=" + b, "beta=" + c)
        field = "alpha" if stage in ("first", "replay") else "beta"
        expected = a if field == "alpha" else c if stage == "edit" else b
        count, cached, first, answer = send(model, document + f"\nReturn only the six digits for {field}.")
        if count < 32768:
            raise RuntimeError("Prompt below 32768 tokens. Increase filler length.")
        return count, cached, first, answer == expected

    passed = True
    with ThreadPoolExecutor(max_workers=args.lanes) as pool:
        for stage in ("first", "replay", "question", "edit"):
            rows = list(pool.map(run, range(args.lanes)))
            total, cached, waits, correct = zip(*rows)
            passed &= all(correct)
            print(stage, "prompt", sum(total), "cached", sum(cached), "recomputed",
                  sum(total) - sum(cached), "max_first_s", round(max(waits), 3),
                  "exact", sum(correct), "/", args.lanes, flush=True)
    if not passed:
        raise SystemExit("Unexpected answers. Check content and finish reasons before comparing latency.")


if __name__ == "__main__":
    main()
