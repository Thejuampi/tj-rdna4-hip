"""Non-tautological Pi/OpenAI-shape E2E regression test against a live --serve endpoint.

Exercises real client defaults that synthetic single-turn benchmarks miss:
  1. OpenAI/Pi defaults: temperature > 0, top_p = 0.95, NO top_k (top_k = 0).
  2. Multi-turn reasoning where Turn 2 strips Turn 1's <self> thinking tokens,
     forcing a >100-token rewind on the live KV + DFlash draft rings.
  3. Verifies observable performance floors (tok/s and speculative acceptance),
     not just functional output equality.

Usage:
  python tests/test_pi_shape.py --base-url http://127.0.0.1:8095/v1 --model "glimmer 1.5"
"""
import argparse
import json
import sys
import time
from urllib.request import Request, urlopen


def chat(base_url, model, messages, max_tokens, temp, timeout):
    body = {
        "model": model,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "seed": 42,
        "reasoning_effort": "high",
        "messages": messages,
    }
    req = Request(
        base_url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    usage = data["usage"]
    msg = data["choices"][0]["message"]
    return {
        "wall_ms": round(wall_ms, 1),
        "prompt": usage["prompt_tokens"],
        "cached": usage.get("muse_cached", 0),
        "comp": usage["completion_tokens"],
        "spec": usage.get("muse_speculative", 0),
        "tps": round(usage.get("response_token/s", 0.0), 1),
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
        "content": msg.get("content") or "",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="glimmer 1.5")
    ap.add_argument("--min-tps", type=float, default=75.0)
    ap.add_argument("--min-spec-ratio", type=float, default=0.35)
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    # Turn 1: OpenAI/Pi defaults (top_k=0, top_p=0.95, high reasoning -> <self> + user)
    # with a >2.3K-token prompt (past the 2048 sliding ring wrap) and >512-token multi-round
    # generation so round=0 (<self>) AND round=1 (user) cross multiple 256-tok page boundaries.
    spec_pad = "\n".join(
        f"// Module {i:03d}: lock-free node layout, hazard-pointer reclamation, CAS retry loop, ABA prevention."
        for i in range(120)
    )
    msgs = [
        {
            "role": "user",
            "content": (
                "Context spec:\n" + spec_pad + "\n\n"
                "Design a lock-free concurrent singly linked list in C11 (Harris-Michael style). "
                "Write a detailed 12-section architecture & invariants specification (at least 400 words) "
                "covering memory ordering, logical deletion marks, physical unlinking, ABA safety, and tests."
            ),
        }
    ]
    r1 = chat(args.base_url, args.model, msgs, max_tokens=1536, temp=0.6, timeout=args.timeout)
    print("TURN 1 (top_k=0, >2.3K prompt, multi-round reasoning+answer):", json.dumps({k: v for k, v in r1.items() if k != "content"}))

    # Turn 2: strip reasoning_content exactly like Pi/OpenAI clients do -> forces >256-tok rewind
    # past hot ring slack, exercising replay_anchor_ (which must survive round=1 crossings!).
    msgs.append({"role": "assistant", "content": r1["content"]})
    msgs.append(
        {
            "role": "user",
            "content": "Now write the complete C11 implementation with concurrent insert, find, delete, and a multi-threaded test.",
        }
    )
    r2 = chat(args.base_url, args.model, msgs, max_tokens=640, temp=0.0, timeout=args.timeout)
    print("TURN 2 (post-<self>-strip deep rewind, code):", json.dumps({k: v for k, v in r2.items() if k != "content"}))

    failures = []
    if r1["prompt"] < 2304:
        failures.append(f"Turn 1 prompt too short to wrap 2048 ring ({r1['prompt']} < 2304)")
    if r1["comp"] < 300:
        failures.append(f"Turn 1 too short to cross 256-tok page boundary ({r1['comp']} tok)")
    if r1["tps"] < args.min_tps:
        failures.append(f"Turn 1 top_k=0 sampled regressed: {r1['tps']} < {args.min_tps} tok/s")
    if r1["spec"] < args.min_spec_ratio * r1["comp"]:
        failures.append(f"Turn 1 speculation too low: {r1['spec']}/{r1['comp']}")
    min_cached = (r1["prompt"] - 1) // 256 * 256
    if r2["cached"] < min_cached:
        failures.append(f"Turn 2 lost replay_anchor on multi-round <self> strip: cached={r2['cached']} < {min_cached}")
    if r2["tps"] < args.min_tps:
        failures.append(f"Turn 2 post-rewind regressed: {r2['tps']} < {args.min_tps} tok/s")
    if r2["spec"] < args.min_spec_ratio * r2["comp"]:
        failures.append(f"Turn 2 DFlash starved after <self> rewind: {r2['spec']}/{r2['comp']}")

    if failures:
        for f in failures:
            print("FAIL:", f, file=sys.stderr)
        sys.exit(1)
    print(f"PASS Pi-shape E2E: T1={r1['tps']} tok/s (spec {r1['spec']}/{r1['comp']}), T2={r2['tps']} tok/s (cached={r2['cached']}, spec {r2['spec']}/{r2['comp']})")


if __name__ == "__main__":
    main()
