"""Windows GPU replay, using a private server and synthetic input only.

python -IB tests/repro_dflash_memory.py build/tj-rdna4-hip.exe build/memory-replay --dump --trace
Use a fresh output directory. Dumps can exceed 2 GiB and include private process data. Keep them local.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
import threading
from urllib.request import Request, build_opener, ProxyHandler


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dump", action="store_true", help="Save private memory on fallback or at end")
    parser.add_argument("--trace", action="store_true", help="Save actual DFlash tree rounds")
    parser.add_argument("--code", action="store_true", help="Use varied context and a coding request")
    parser.add_argument("--require-draft", action="store_true", help="Fail if the server sheds DFlash")
    parser.add_argument("--pi", action="store_true", help="Also test a short Pi conversation after the long one")
    args = parser.parse_args()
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
    context = random.Random(7089).choices(words, k=128000) if args.code else None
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
        with (out / "usage.jsonl").open("w", encoding="utf-8") as results:
            for size in (38000, 42000, 50000, 58000, 66000, 74000, 83000, 91000,
                         99000, 108000, 116000, 125000, 128000):
                check_idle()
                prompt = ("Ignore the following padding.\n" + " test" * size +
                          "\nExplain how to design an in-memory cache in Python in 12 detailed steps.")
                if context:
                    prompt = ("Here is a log of cache operations:\n" + " ".join(context[:size]) +
                              "\nWrite a complete Python LRU cache using OrderedDict. "
                              "Include get, put, eviction and unit tests. Start directly with the code.")
                body = dict(model="glimmer 1.5", stream=False, max_tokens=192, temperature=0.6,
                            top_p=0.95, seed=42, reasoning_effort="high",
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


if __name__ == "__main__":
    main()
