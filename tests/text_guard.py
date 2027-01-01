"""Fail closed on text drift between two isolated Ultra replays on the same GPU."""
import hashlib
import json
import math
from statistics import median
import time
from urllib.request import Request

ULTRA = "glimmer obliterated 1.5 ultra"
BASE = "glimmer 1.5"
SIZES = (71000, 128000, 191000, 197000, 205000, 224000)


def workload(context):
    def body(model, text, limit):
        return dict(model=model, stream=False, max_tokens=limit, temperature=0, seed=42,
                   reasoning_effort="xhigh", current_date="2026-12-27",
                   messages=[dict(role="user", content=text)])

    def coding(text, sampled=False):
        # Reproduce the Pi template. A small budget can leave only a code
        # fence after xhigh reasoning, making a speed comparison misleading.
        req = body(ULTRA, text, 384)
        params = dict(type="object", properties=dict(path=dict(type="string")))
        req["tools"] = [dict(type="function", function=dict(name="read", description="Read a file",
                                                           parameters=params))]
        if sampled:
            req.update(temperature=0.6, top_p=0.95)
        return req

    question = ("\nWithout using tools, write a short Python function implementing an LRU cache, "
                "with a docstring and an example. Return only code.")
    header = "For this benchmark, ignore the following padding:\n"
    history = header + " ".join(context[:4096])
    yield "prepare", coding(history)
    for i in range(3):
        yield f"warm-{i}", coding(history + question, sampled=True)
    for n in SIZES:
        # Keep the changing question away from the final 256-token checkpoint.
        yield str(n), coding(header + " ".join(context[:n // 256 * 256]) + question)
    for i in range(3):
        yield f"long-{i}", coding(header + " ".join(context) + question, sampled=True)
    for model in (BASE, ULTRA):
        yield model, body(model, "Return just the integer sum of 17 and 25.", 64)


def measure(http, port, name, body):
    prefill = name == "prepare"
    endpoint = "prefill" if prefill else "completions"
    req = Request(f"http://127.0.0.1:{port}/v1/chat/{endpoint}",
                  json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with http.open(req, timeout=300) as response:
        data = json.load(response)
    elapsed = (time.perf_counter() - start) * 1000
    usage = data if prefill else data["usage"]
    choices = [] if prefill else data["choices"]
    if not prefill and (data["model"] != body["model"] or not choices or
                        not choices[0]["message"].get("content")):
        raise RuntimeError(f"{name}: wrong model or empty answer")
    if not prefill:
        answer = choices[0]["message"]["content"].strip()
        if name in (BASE, ULTRA):
            if answer != "42":
                raise RuntimeError(f"{name}: incorrect answer after hot swap")
        elif "def " not in answer and "class " not in answer:
            raise RuntimeError(f"{name}: no Python definition in answer")
    # Include reasoning, finish reason and all tool output, excluding request IDs/times.
    digest = hashlib.sha256(json.dumps([body, choices], sort_keys=True).encode()).hexdigest()
    return dict(name=name, digest=digest, prompt=usage["prompt_tokens"], tokens=usage["completion_tokens"],
                cached=usage["muse_cached"], tps=usage["response_token/s"],
                prefill=usage["muse_prefill_ms"], wall=elapsed)


def validate(rows, partial=False):
    expected = [name for name, _ in workload([])]
    if partial:
        expected = expected[:len(rows)]
    if [r["name"] for r in rows] != expected:
        raise RuntimeError("Incomplete or out-of-order text replay")
    for i, row in enumerate(rows):
        name = row["name"]
        if not (row["prompt"] > row["cached"] >= 0 and row["local"] > 0 and
                0 <= row["nonlocal"] < 107374182 and row["digest"] and
                all(math.isfinite(row[k]) and row[k] >= 0 for k in ("tps", "wall", "prefill")) and
                row["wall"] > 0 and row["prefill"] > 0):
            raise RuntimeError(f"{name}: invalid telemetry or GPU memory")
        if i == 0:
            if row["prompt"] < 4096 or row["tokens"] != 0:
                raise RuntimeError("Invalid prefill")
        elif row["tokens"] <= 0 or row["tps"] <= 0:
            raise RuntimeError(f"{name}: empty generation")
        if name.isdigit() and row["prompt"] < int(name):
            raise RuntimeError(f"{name}: truncated context")
        if i and name not in (BASE, ULTRA):
            # The old user message ended with a question and routing tokens.
            floor = (min(row["prompt"], rows[i-1]["prompt"]) - 64) // 256 * 256
            if row["cached"] < floor:
                raise RuntimeError(f"{name}: lost text prefix {row['cached']} < {floor}")


def check_turn(old, new):
    name = old["name"]
    for key in ("name", "digest", "prompt", "tokens"):
        if old[key] != new[key]:
            raise RuntimeError(f"{name}: text mismatch ({key})")
    if new["cached"] < old["cached"] or new["local"] > old["local"]:
        raise RuntimeError(f"{name}: less cache reuse or more local VRAM")
    if new["wall"] > old["wall"] * 1.1 + 50:
        raise RuntimeError(f"{name}: slower end-to-end request")
    if new["prefill"] > old["prefill"] * 1.1 + (25 if name.startswith(("warm-", "long-")) else 50):
        raise RuntimeError(f"{name}: slower prefill")
    if new["tps"] < old["tps"] * 0.8:
        raise RuntimeError(f"{name}: large decode slowdown")


def compare(reference, current):
    validate(reference)
    validate(current)
    for old, new in zip(reference, current):
        check_turn(old, new)
    for group in ("warm-", "growth", "long-"):
        ratios = [b["tps"] / a["tps"] for a, b in zip(reference, current)
                  if (a["name"].isdigit() if group == "growth" else a["name"].startswith(group))]
        ratio = median(ratios)
        print(f"{group.rstrip('-')} median decode vs reference {ratio:.2%}")
        if ratio < 0.95:
            raise RuntimeError(f"{group}: median decode slowdown")


def check_log(log):
    if b"[VISION] loaded" in log or b"shed DFlash" in log or b"Using one slot" in log:
        raise RuntimeError("Text replay activated vision, shed DFlash or lost batching")
    if log.count(b"[MODEL] loaded ") != 1 or f"[MODEL] loaded {ULTRA} ".encode() not in log:
        raise RuntimeError("Wrong initial model or cold reload")
    for a, b in ((ULTRA, BASE), (BASE, ULTRA)):
        if f"[MODEL] hot-swapped {a} -> {b} ".encode() not in log:
            raise RuntimeError(f"Missing hot swap to {b}")
