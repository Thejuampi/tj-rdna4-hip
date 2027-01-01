"""Run against an idle local Ultra server. Changes the live prompt cache.

python -IB tests/check_vision_http.py picture.png --expect "AX-7392" --expect "SUCCESS"
"""
import argparse
import base64
import json
import re
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--expect", action="append", required=True)
    parser.add_argument("--question", default="Read all text in this image. Return only the text.")
    parser.add_argument("--rollback-cycles", type=int, default=0,
                        help="Exercise GPU unload and restoration with malformed images before the OCR check")
    parser.add_argument("--server-log", type=Path, help="Live server stdout, required for rollback checks")
    args = parser.parse_args()
    raw = args.image.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    else:
        parser.error("Use a PNG or JPEG")
    image = "data:" + mime + ";base64," + base64.b64encode(raw).decode()
    http = build_opener(ProxyHandler({}))
    root = f"http://127.0.0.1:{args.port}"
    model = "glimmer obliterated 1.5 ultra"
    with http.open(root + "/health", timeout=5) as response:
        if json.load(response)["active_model"] != model:
            raise RuntimeError("Select Ultra before the test")

    def chat(label, content, *, corrupt=False):
        body = dict(model=model, temperature=0, stream=False, max_tokens=128,
                    reasoning_effort="off", messages=[dict(role="user", content=content)])
        req = Request(root + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = perf_counter()
        try:
            with http.open(req, timeout=120) as response:
                data = json.load(response)
        except HTTPError as error:
            message = error.read(1024).decode(errors="replace")
            if corrupt and error.code == 400 and "Vision error" in message:
                return
            raise RuntimeError(message) from error
        if corrupt:
            raise RuntimeError("Expected an invalid image response")
        answer = data["choices"][0]["message"]["content"].strip()
        usage = data["usage"]
        print(label, f"{perf_counter()-start:.3f}s", usage["prompt_tokens"], "tokens,",
              usage["muse_cached"], "cached,", repr(answer), flush=True)
        return answer, usage

    if args.rollback_cycles:
        if not args.server_log or args.rollback_cycles < 2:
            parser.error("Use --server-log and at least two rollback cycles")
        start = args.server_log.stat().st_size
        broken = "data:" + mime + ";base64," + base64.b64encode(raw[:24]).decode()
        for _ in range(args.rollback_cycles):
            chat("rollback", [dict(type="image_url", image_url=dict(url=broken)),
                              dict(type="text", text=args.question)], corrupt=True)
        with args.server_log.open("rb") as f:
            f.seek(start)
            events = f.read().decode(errors="replace")
        samples = re.findall(r"\[VISION\] restored LOCAL=([\d.]+)/.*?NON_LOCAL=([\d.]+) MiB draft=1", events)
        if len(samples) != args.rollback_cycles or events.count("[VISION] parked LOCAL=") != len(samples):
            raise RuntimeError("Every cycle must offload and restore with DFlash resident")
        local, shared = [list(map(float, column)) for column in zip(*samples)]
        if max(shared) >= 102.4 or max(shared) - min(shared) > 0.5 or max(local) - min(local) > 2:
            raise RuntimeError(f"Unstable residency after repeated unloads (MiB) {samples}")
        print(f"PASS {len(samples)} rollbacks, LOCAL {local[-1]} MiB, NON_LOCAL {shared[-1]} MiB")

    text = "Return just the integer sum of 17 and 25."
    before, _ = chat("text", text)
    content = [dict(type="image_url", image_url=dict(url=image)), dict(type="text", text=args.question)]
    first, cold = chat("image", content)
    again, warm = chat("repeat", content)
    after, _ = chat("text after image", text)
    if before != "42" or after != before:
        raise RuntimeError("Incorrect text answer")
    if cold["prompt_tokens"] != warm["prompt_tokens"] or warm["muse_cached"] < (warm["prompt_tokens"]-1)//256*256:
        raise RuntimeError("Mixed prefix reuse failed")
    for expected in args.expect:
        if any(expected.casefold() not in a.casefold() for a in (first, again)):
            raise RuntimeError(f"Missing expected text {expected!r}")


if __name__ == "__main__":
    main()
