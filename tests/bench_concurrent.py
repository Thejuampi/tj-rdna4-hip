"""Benchmark one already-running OpenAI endpoint per run.

Use the same --clients and prompts for both runs. Restart the server with
--max-slots 2 between runs. --slots labels the configuration, it does not
change a running server.

python tests/bench_concurrent.py --slots 1 --model local --out build/b1.json
python tests/bench_concurrent.py --slots 2 --model local --baseline build/b1.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median
import threading
import time
from urllib.request import Request, urlopen


def run_stream(url, body, barrier, timeout):
    request = Request(url, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Accept": "text/event-stream"})
    barrier.wait(timeout=timeout)
    start = time.perf_counter()
    first = last = None
    gap = 0.0
    usage = finish = None
    digest = hashlib.sha256()
    with urlopen(request, timeout=timeout) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected SSE from chat/completions")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            packet = json.loads(data)
            if "error" in packet:
                raise RuntimeError(packet["error"])
            usage = packet.get("usage") or usage
            for choice in packet.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                for key in ("reasoning_content", "content"):
                    text = delta.get(key)
                    if text:
                        now = time.perf_counter()
                        first = first or now
                        gap = max(gap, now - (last or now))
                        last = now
                        digest.update(text.encode())
        else:
            raise RuntimeError("stream ended before [DONE]")
    end = time.perf_counter()
    if not first or not usage or not finish or usage["completion_tokens"] <= 0:
        raise RuntimeError("missing text, finish reason, or completion token count")
    tokens = usage["completion_tokens"]
    return start, end, {
        "tokens": tokens, "ttft_ms": (first - start) * 1000,
        "max_text_gap_ms": gap * 1000, "elapsed_s": end - start,
        "tok_s": tokens / (end - start), "finish": finish,
        "text_sha256": digest.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--slots", required=True, type=int, choices=(1, 2))
    parser.add_argument("--model", required=True)
    parser.add_argument("--clients", default=2, type=int, choices=range(1, 17))
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--max-tokens", default=512, type=int)
    parser.add_argument("--timeout", default=300, type=float)
    parser.add_argument("--prompt", action="append", help="repeat for different streams")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.max_tokens, args.timeout) <= 0 or args.warmup < 0:
        parser.error("rounds, token limit and timeout must be positive, warmup must be nonnegative")
    prompts = args.prompt or [
        "Write a complete Python implementation of a B-tree with insertion, search and unit tests.",
        "Write a complete Python implementation of an LRU cache with TTL, statistics and unit tests.",
    ]
    workload = dict(model=args.model, clients=args.clients, max_tokens=args.max_tokens,
                    prompts=prompts, warmup=args.warmup, rounds=args.rounds)
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if args.slots != 2 or baseline["slots"] != 1 or baseline["workload"] != workload:
            parser.error("comparison requires a B=1 baseline with the same workload and a B=2 run")
    rows = []
    url = args.base_url.rstrip("/") + "/chat/completions"
    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        for iteration in range(-args.warmup, args.rounds):
            barrier = threading.Barrier(args.clients)
            jobs = []
            for i in range(args.clients):
                body = dict(model=args.model, stream=True, stream_options=dict(include_usage=True),
                            max_tokens=args.max_tokens, temperature=0, seed=42 + i, reasoning_effort="off",
                            messages=[dict(role="user", content=prompts[i % len(prompts)])])
                jobs.append(pool.submit(run_stream, url, body, barrier, args.timeout))
            results = [job.result() for job in jobs]
            wall = max(r[1] for r in results) - min(r[0] for r in results)
            streams = [r[2] for r in results]
            tps = sum(s["tokens"] for s in streams) / wall
            if iteration >= 0:
                rows.append(dict(wall_s=wall, aggregate_tok_s=tps, streams=streams))
    summary = dict(slots=args.slots, workload=workload, runs=rows,
                   median_aggregate_tok_s=median(r["aggregate_tok_s"] for r in rows),
                   median_ttft_ms=median(s["ttft_ms"] for r in rows for s in r["streams"]))
    if baseline:
        summary["speedup_vs_b1"] = summary["median_aggregate_tok_s"] / baseline["median_aggregate_tok_s"]
    output = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
