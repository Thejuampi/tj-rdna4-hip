"""Windows GPU replay, using a private server and synthetic input only.

python -IB tests/repro_dflash_memory.py build/tj-rdna4-hip.exe build/memory-replay --dump --trace
python -IB tests/repro_dflash_memory.py build/tj-rdna4-hip.exe build/ultra-224k --long --code
Use a fresh output directory. Dumps can exceed 2 GiB and include private process data. Keep them local.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
import sys
import threading
from urllib.request import Request, build_opener, ProxyHandler

sys.path.insert(0, str(Path(__file__).resolve().parent))  # support python -I
import text_guard

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def check_idle():
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", 8095))


def dump_child(proc, path):
    import msvcrt
    # Include private read/write pages, threads, unloaded modules and the address
    # map. Avoid faulting the memory-mapped GGUF files or reading GPU mappings.
    write = ctypes.WinDLL("dbghelp", use_last_error=True).MiniDumpWriteDump
    ptr = ctypes.c_void_p
    write.argtypes = [ptr, ctypes.c_uint32, ptr, ctypes.c_uint32, ptr, ptr, ptr]
    with path.open("xb+") as f:
        if not write(int(proc._handle), proc.pid, msvcrt.get_osfhandle(f.fileno()),
                     0x200 | 0x800 | 0x1000 | 0x20 | 0x20000, None, None, None):
            raise ctypes.WinError(ctypes.get_last_error())
        f.seek(0)
        magic, _, count, offset = struct.unpack("<4sIII", f.read(16))
        f.seek(offset)
        streams = {kind for kind, _, _ in struct.iter_unpack("<III", f.read(12 * count))}
        if magic != b"MDMP" or not {3, 4, 5, 16}.issubset(streams):
            raise RuntimeError(f"Incomplete dump {streams}")
    print("Dump", path, path.stat().st_size, flush=True)


def gpu_memory(pid):
    cmd = (f"Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
           f"-Filter \"Name LIKE 'pid_{pid}_%'\" | Where-Object Name -like 'pid_{pid}_*' | "
           "Select-Object Name,LocalUsage,NonLocalUsage,DedicatedUsage,SharedUsage,TotalCommitted | "
           "ConvertTo-Json -AsArray -Compress")
    data = subprocess.check_output(["pwsh", "-NoProfile", "-Command", cmd], creationflags=HIDDEN, timeout=15)
    return json.loads(data or b"[]")


def verify_long_draft(log, expected=None):
    # muse_speculative includes local suffix copies, even after DFlash is gone.
    # Group the self/tool/answer rounds of each sequential HTTP request.
    turns = []
    for line in log.splitlines():
        if b"shed DFlash" in line:
            raise RuntimeError("DFlash was shed during the replay")
        match = re.search(rb"\[HTTP\] round=(\d+) .*prompt=(\d+) dflash_rounds=(\d+)", line)
        if match:
            index, prompt, rounds = map(int, match.groups())
            if index == 0:
                turns.append([prompt, 0])
            if turns:
                turns[-1][1] += rounds
    if expected is not None:
        if [p for p, _ in turns] != expected or any(n == 0 for _, n in turns[:-2]):
            raise RuntimeError(f"Incomplete HTTP trace or missing DFlash rounds: {turns}")
    long_turns = [(p, n) for p, n in turns if p >= 200000]
    if not long_turns or any(n == 0 for _, n in long_turns):
        raise RuntimeError(f"Missing neural draft rounds at 200K+ tokens: {long_turns}")
    print("DFlash (prompt, rounds)", long_turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dump", action="store_true", help="Save private memory on fallback or at end")
    parser.add_argument("--trace", action="store_true", help="Save actual DFlash tree rounds")
    parser.add_argument("--code", action="store_true", help="Use varied context and a coding request")
    parser.add_argument("--require-draft", action="store_true", help="Fail if the server sheds DFlash")
    parser.add_argument("--long", action="store_true", help="Require Ultra xhigh DFlash through 224K tokens")
    parser.add_argument("--pi", action="store_true", help="Also test a short Pi conversation after the long one")
    guard = parser.add_mutually_exclusive_group()
    guard.add_argument("--text-reference", action="store_true", help="Record a validated Ultra text reference")
    guard.add_argument("--compare-text", type=Path, help="Require parity with a previous reference directory")
    args = parser.parse_args()
    reference = None
    if args.compare_text:
        reference = json.loads((args.compare_text / "text.json").read_text(encoding="utf-8"))
        text_guard.validate(reference)
    text_test = args.text_reference or reference is not None
    if text_test:
        if args.pi or args.dump or args.trace:
            parser.error("Run the text comparison separately from Pi, dumps and tracing")
        args.long = args.code = True
    if os.name != "nt":
        parser.error("This replay needs WDDM on Windows")
    check_idle()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [str(args.exe.resolve()), "--serve", "--host", "127.0.0.1", "--port", str(port),
           "--max-slots", "2", "--models-config", str(ROOT / "models.config.json"),
           "--kv-cache-dir", str(out / "cache"), "--kv-cache-mib", "0", "--spec-sample=reject"]
    env = {k: v for k, v in os.environ.items() if k.upper() in
           {"SYSTEMROOT", "PATH", "TEMP", "TMP", "LOCALAPPDATA", "USERPROFILE", "WINDIR", "APPDATA"}}
    sdk = Path(env["LOCALAPPDATA"]) / "Programs/Python/Python315/Lib/site-packages/_rocm_sdk_core/bin"
    env["PATH"] = str(sdk) + os.pathsep + env["PATH"]
    if args.trace:
        env["RDNA4_TREE_TRACE"] = str(out / "trees.bin")
    words = "read write item key value update list data add set get time file line size name".split()
    # Cross both old growth boundaries (768 and 800 pages) in separate turns.
    sizes = (text_guard.SIZES if args.long else
             (38000, 42000, 50000, 58000, 66000, 74000, 83000, 91000,
              99000, 108000, 116000, 125000, 128000))
    context = random.Random(7089).choices(words, k=max(sizes)) if args.code else None
    ready, shed, loaded = threading.Event(), threading.Event(), threading.Event()
    http = build_opener(ProxyHandler({}))
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=HIDDEN)

    def record():
        with (out / "server.log").open("wb") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if b"[MODEL] loaded" in line:
                    ready.set()
                if b"[DRAFT] DFlash" in line:
                    loaded.set()
                if b"shed DFlash" in line:
                    shed.set()
        ready.set()

    reader = threading.Thread(target=record, daemon=True)
    reader.start()
    try:
        if not ready.wait(90) or not loaded.is_set() or proc.poll() is not None:
            raise RuntimeError(f"Startup failed, see {out / 'server.log'}")
        rows = []
        with (out / "usage.jsonl").open("w", encoding="utf-8") as results:
            if text_test:
                sizes = ()  # workload() drives the full growth sequence and hot repeats.
                for name, body in text_guard.workload(context):
                    check_idle()
                    row = text_guard.measure(http, port, name, body)
                    gpu = gpu_memory(proc.pid)
                    if not gpu or shed.is_set():
                        raise RuntimeError(f"{name}: missing GPU telemetry or DFlash shed")
                    row["local"] = sum(g["LocalUsage"] for g in gpu)
                    row["nonlocal"] = sum(g["NonLocalUsage"] for g in gpu)
                    rows.append(row)
                    print(json.dumps(row), file=results, flush=True)
                    print(name, row, flush=True)
                    text_guard.validate(rows, partial=True)
                    if reference is not None:
                        text_guard.check_turn(reference[len(rows)-1], row)
            for size in sizes:
                check_idle()
                prompt = ("Ignore the following padding.\n" + " test" * size +
                          "\nExplain how to design an in-memory cache in Python in 12 detailed steps.")
                if context:
                    prompt = ("Here is a log of cache operations:\n" + " ".join(context[:size]) +
                              "\nWrite a complete Python LRU cache using OrderedDict. "
                              "Include get, put, eviction and unit tests. Start directly with the code.")
                body = dict(model="glimmer obliterated 1.5 ultra" if args.long else "glimmer 1.5",
                            stream=False, max_tokens=192, temperature=0.6,
                            top_p=0.95, seed=42, reasoning_effort="xhigh" if args.long else "high",
                            messages=[dict(role="user", content=prompt)])
                req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                              json.dumps(body).encode(), {"Content-Type": "application/json"})
                with http.open(req, timeout=180) as response:
                    usage = json.load(response)["usage"]
                sample = dict(size=size, usage=usage, shed=shed.is_set(), gpu=gpu_memory(proc.pid))
                print(json.dumps(sample), file=results, flush=True)
                print(size, usage.get("muse_cached"), usage.get("muse_speculative"),
                      usage.get("response_token/s"), sample["gpu"], flush=True)
                if not sample["gpu"] or any(g["NonLocalUsage"] >= 107374182 for g in sample["gpu"]):
                    raise RuntimeError("Missing GPU telemetry or NON_LOCAL at/above the cap")
                if shed.is_set():
                    break
        if args.dump:
            dump_child(proc, out / "engine.dmp")
        if args.pi:
            check_idle()
            with (out / "pi.log").open("wb") as log:
                subprocess.run([sys.executable, "-IB", str(ROOT / "tests/test_pi_shape.py"),
                                "--base-url", f"http://127.0.0.1:{port}/v1"],
                               check=True, timeout=390, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=HIDDEN)
        if args.require_draft and shed.is_set():
            raise RuntimeError("DFlash was shed during the replay")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=30)
        reader.join(timeout=10)
    if text_test:
        log = (out / "server.log").read_bytes()
        text_guard.check_log(log)
        verify_long_draft(log, [r["prompt"] for r in rows[1:]])
        text_guard.validate(rows)
        if reference is not None:
            text_guard.compare(reference, rows)
        (out / "text.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print("PASS Ultra text reference" if reference is None else "PASS Ultra text comparison")
    elif args.long:
        verify_long_draft((out / "server.log").read_bytes())


if __name__ == "__main__":
    main()
