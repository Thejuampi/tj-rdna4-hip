"""Compare greedy DFlash runs against the same local model on :8095.

Run once per build, keeping the same model and flags. Compare sha256, prompt
and output lengths before comparing decode speeds. Cycle recovery can enable
sampling. Use an idle server since these long synthetic inputs replace hot KV.
"""
import argparse
import hashlib
import json
from urllib.request import Request, build_opener, ProxyHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[83000, 99000, 116000])
    parser.add_argument("--cases", nargs="+", choices=["cache", "prose", "code"])
    args = parser.parse_args()
    if not all(0 <= size <= 128000 for size in args.sizes):
        parser.error("Expected 0 through 128000 padding tokens")
    http = build_opener(ProxyHandler({}))
    for size in args.sizes:
        for label, query, limit in [
            ("cache", "Explain how to design an in-memory cache in Python in 12 detailed steps.", 192),
            ("prose", "Explicá por qué cae el rendimiento de la generación especulativa. "
                      "Incluí ejemplos concretos en español.", 320),
            ("code", "Write a complete Python LRU cache using OrderedDict. Include get, put, "
                     "eviction and unit tests. Start directly with the code.", 320),
        ]:
            if args.cases and label not in args.cases:
                continue
            prompt = "Ignore the following padding.\n" + " test" * size + "\n" + query
            body = dict(model="glimmer 1.5", stream=False, max_tokens=limit,
                        temperature=0, seed=42, reasoning_effort="high",
                        messages=[dict(role="user", content=prompt)])
            req = Request("http://127.0.0.1:8095/v1/chat/completions",
                          json.dumps(body).encode(), {"Content-Type": "application/json"})
            with http.open(req, timeout=240) as response:
                result = json.load(response)
            usage = result["usage"]
            choice = result["choices"][0]
            answer = choice["message"].get("content") or ""
            digest = hashlib.sha256(json.dumps(result["choices"], sort_keys=True).encode()).hexdigest()
            print(json.dumps(dict(size=size, case=label, prompt=usage["prompt_tokens"],
                                  tokens=usage["completion_tokens"], cached=usage["muse_cached"],
                                  speculative=usage["muse_speculative"], ms=usage["muse_decode_ms"],
                                  retries=usage["muse_retries"], finish=choice["finish_reason"],
                                  answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                                  tps=usage["response_token/s"], sha256=digest)), flush=True)


if __name__ == "__main__":
    main()
