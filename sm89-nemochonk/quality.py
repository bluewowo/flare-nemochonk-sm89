import json, time, random, urllib.request as u, sys
import os

url = "http://127.0.0.1:" + os.getenv("QPORT", "8085")


def api(path, **req):
    with u.urlopen(
        u.Request(
            url + path,
            json.dumps(req, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=2100,
    ) as f:
        return json.load(f)


def ledger(n):
    rng = random.Random(2345)
    lines = ["本次仓库审计档案。仅有三枚复核签章，请以档案中的签章为准。\n"]
    for i in range(n):
        for name, value, at in [
            ("甲", "SKY-594", n // 8),
            ("乙", "OAK-381", n // 2),
            ("丙", "WAX-716", n * 7 // 8),
        ]:
            if i == at:
                lines.append(f"重要记录，本次审计复核签章{name}为 {value}。\n")
        lines.append(
            f'{i:05} {rng.choice(["苏州","南昌","天水","重庆","成都","哈尔滨"])}，仓位 {rng.randrange(9999):04d}，净重 {rng.randrange(5000)} kg，流水号 {rng.randrange(999999)}。\n'
        )
    return "".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: quality.py OUTPUT_PREFIX")
    model = json.load(u.urlopen(url + "/v1/models"))["data"][0]["id"]
    n = round(500000 * 500 / api("/tokenize", prompt=ledger(500))["count"])
    prefix = ledger(n)
    for ix, prompt in enumerate(
        [
            "请依次仅返回复核签章甲、乙、丙的签章值。",
            "请写一篇1500字的仓库审计技术方案，分节写明数据校验、复核流程和统计异常处理。",
            "Write a complete Python parser and a unit-test suite for the above inventory format. Include all error handling and examples.",
            "把本次三枚复核签章按丙、乙、甲顺序列出。只输出三个值。",
        ]
    ):
        import pathlib

        start = time.monotonic()
        print(time.strftime("%T"), ix, "begin", file=sys.stderr, flush=True)
        r = api(
            "/v1/chat/completions",
            model=model,
            seed=12345,
            temperature=1,
            reasoning_effort="none",
            max_tokens=131072,
            messages=[dict(role="user", content=prefix + prompt)],
        )
        t = r["timings"]
        c = r["choices"][0]
        with pathlib.Path(sys.argv[1] + f".{ix}.txt").open("x") as output:
            output.write(c["message"].get("content") or "")
        print(time.strftime("%T"), ix, "end", file=sys.stderr, flush=True)
        print(
            json.dumps(
                dict(
                    max_tokens=131072,
                    elapsed=round(time.monotonic() - start, 2),
                    prefill_ms=t.get("prompt_ms"),
                    ix=ix,
                    rows=n,
                    pt=r["usage"]["prompt_tokens"],
                    hit=t["cache_n"],
                    n=t["predicted_n"],
                    tps=round(t["predicted_per_second"], 2),
                    stop=c["finish_reason"],
                    reasoning_chars=len(c["message"].get("reasoning_content") or ""),
                    visible_chars=len(c["message"].get("content") or ""),
                    answer=(c["message"].get("content") or "")[:146],
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
