"""Capture HIP dispatches with AMD Radeon Developer Panel CLI or summarize .rgp files."""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading


def chunks(path):
    """Read just the profiler's uncompressed metadata and derived counters (AMD RDF v3)."""
    entry = struct.Struct("<16sIIQQQQQ")
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        magic, version, _, index, length = struct.unpack("<8sIIQQ", f.read(32))
        if (magic != b"AMD_RDF " or version != 3 or length % entry.size or
                index + length > size):
            raise ValueError(f"{path} is not an AMD RDF v3 trace")
        for offset in range(index, index + length, entry.size):
            f.seek(offset)
            tag, codec, ver, head, nhead, data, ndata, _ = entry.unpack(f.read(entry.size))
            tag = tag.rstrip(b"\0")
            if tag not in (b"TraceConfig", b"DerivedSpmCtr"):
                continue
            if codec or ver != 1 or head + nhead > size or data + ndata > size:
                raise ValueError(f"Unsupported or truncated {tag!r} chunk")
            f.seek(head)
            header = f.read(nhead)
            f.seek(data)
            yield tag, header, f.read(ndata)


def summarize(path):
    cfg = None
    counters = {}
    samples = None
    for tag, header, body in chunks(path):
        if tag == b"TraceConfig":
            cfg = json.loads(body.rstrip(b"\0"))["controller"]["config"]
            continue
        session, idx, children, unit, nname, ndesc = struct.unpack("<6I", header)
        nbytes = len(body) - children * 4 - nname - ndesc
        if (session or idx in counters or nbytes <= 0 or nbytes % 8 or
                (samples is not None and samples != nbytes // 8)):
            raise ValueError("Expected one complete hardware counter session")
        samples = nbytes // 8
        total = math.fsum(value for value, in struct.iter_unpack("<d", body[:nbytes]))
        refs = struct.unpack_from(f"<{children}I", body, nbytes)
        start = nbytes + 4 * children
        name = body[start:start + nname].decode()
        counters[idx] = name, unit, refs, total
    if not cfg or not counters:
        raise ValueError("No hardware counters. Capture with --rgp-counter-collection.")
    print(f"{path}  {cfg['captureRenderOpCount']} {cfg['renderOpMode']} operations, "
          f"{samples:,} counter samples")
    for name, unit, refs, total in counters.values():
        # RDP stores requests before hits, and busy GPU cycles before stalled
        # cycles. Sum the underlying counts so idle samples carry zero weight.
        if unit == 1 and len(refs) >= 2:
            denom, numer = (counters[i][3] for i in refs[:2])
            if denom:
                print(f"  {name:26} {100 * numer / denom:8.3f} %")
        elif unit == 4 and name in ("Fetch size", "Write size", "PCIe bytes"):
            print(f"  {name:26} {total / 1e9:8.4f} GB")
    return cfg


def capture(args):
    out = args.out.resolve()
    exe = args.exe.resolve(strict=True)
    model = args.model.resolve(strict=True)
    log = out.with_suffix(".rdp.log")
    if out.suffix.lower() != ".rgp" or out.exists() or log.exists():
        raise ValueError("Choose a new .rgp path for the capture and its .rdp.log")
    if args.start < 1 or args.count < 1:
        raise ValueError("Dispatch start and count must be positive")
    out.parent.mkdir(parents=True, exist_ok=True)
    # RDP CLI 1.0 writes captureRenderOpCount=1 unless render-op-count is set.
    command = [args.rdp, "--verbose", "--mode", "profiling", "--process", exe.stem,
               "--output", out, "--rgp-capture-mode", "dispatch",
               "--rgp-auto-capture", f"dispatch:{args.start}:{args.count}",
               "--rgp-render-op-count", str(args.count), "--rgp-counter-collection"]
    prompt = ("Write a long essay about a lighthouse keeper recovering after a storm. "
              "At least 800 words.")
    app = [exe, "--model", model, "--no-spec", "--prompt", prompt, "--max-new", "98"]
    ready = threading.Event()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log.open("xb") as stream, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=flags,
    ) as panel:
        def listen():
            for line in panel.stdout:
                stream.write(line)
                if b"Waiting for GPU application to connect" in line:
                    ready.set()
            ready.set()

        reader = threading.Thread(target=listen)
        reader.start()
        try:
            # On Windows RDP 1.0 can buffer its readiness line until the HIP
            # process connects. Give it a startup window when stdout is piped.
            ready.wait(3)
            if panel.poll() is not None:
                raise RuntimeError(f"Radeon Developer Panel did not start. See {log}")
            result = subprocess.run(app, stdout=subprocess.PIPE, timeout=120,
                                    creationflags=flags, check=True)
            if b"draft=none, spec=off" not in result.stdout or b"[ESCAPE]" in result.stdout:
                raise RuntimeError("Expected uninterrupted raw decode on the base model")
            if panel.wait(timeout=30) or not out.is_file():
                raise RuntimeError(f"Capture failed. See {log}")
        finally:
            if panel.poll() is None:
                try:
                    panel.stdin.write(b"q\n")
                    panel.stdin.flush()
                    panel.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    panel.terminate()
            reader.join()
    cfg = summarize(out)
    if (cfg.get("renderOpMode") != "dispatch" or
            cfg.get("preparationStartRenderOp") != args.start or
            cfg.get("captureRenderOpCount") != args.count):
        raise ValueError("RDP recorded a different dispatch range than requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("capture", help="Launch one Windows HIP process under RDP")
    record.add_argument("--rdp", default="RadeonDeveloperPanelCLI.exe")
    record.add_argument("--exe", type=Path, default=Path("build/tj-rdna4-hip.exe"))
    record.add_argument("--model", type=Path, required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--start", type=int, default=6600)
    record.add_argument("--count", type=int, default=631,
                        help="Dispatches to capture (631 for raw Glimmer decode, 787 for v0.7.0)")
    read = commands.add_parser("report", help="Summarize existing AMD RGP counter traces")
    read.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "capture":
        capture(args)
    else:
        for path in args.traces:
            summarize(path)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, struct.error, subprocess.SubprocessError) as e:
        sys.exit(str(e))
