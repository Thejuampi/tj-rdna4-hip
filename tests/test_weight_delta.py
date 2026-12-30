"""CPU-only PEFT conversion and GLMDLT01 wire-format tests. Use --legacy
to also hash the configured base GGUF for every original sidecar.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "scripts/convert_peft_lora_to_delta.py"
ADAPTER = ROOT / "hf_adapter/adapter_model.safetensors"
FIDELITY = ROOT / "hf_adapter/merge_fidelity.json"
THINKINGLESS = ROOT / "patches/glimmer-1.5-thinkingless.patch"
SHAPES = [(6656, 4096), (6656, 19968), (4096, 6656)]


def run(cmd, error=None, **kwargs):
    result = subprocess.run(cmd, text=True, capture_output=True, **kwargs)
    if result.returncode != (0 if error is None else 1) or (error and error not in result.stderr):
        raise RuntimeError(f"{cmd}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def compile_reader(work):
    sdk = Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Python315/Lib/site-packages/_rocm_sdk_core"
    cc = os.environ.get("RDNA4_HOST_CXX") or sdk / "lib/llvm/bin/clang++.exe"
    reader = work / "test_weight_delta.exe"
    run([cc, "--target=x86_64-pc-windows-msvc", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
         "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-D__HIP_PLATFORM_AMD__=1", "-I", ROOT / "src",
         "-isystem", sdk / "include", ROOT / "tests/test_weight_delta.cpp", ROOT / "src/weight_delta.cpp",
         "-o", reader], env=dict(os.environ, TMP=str(work), TEMP=str(work)))
    return reader


def check_reader(reader, path, base):
    data = path.read_bytes()
    assert sha256(data[:-32]).digest() == data[-32:]
    magic, hidden, layers, mode, count = struct.unpack_from("<8s4I", data)
    assert (magic, hidden, layers) == (b"GLMDLT01", 6656, 52)
    slots, pos = [], 56
    for _ in range(count):
        layer, branch, rank, k = struct.unpack_from("<4I", data, pos)
        rows, width = SHAPES[branch]
        assert k == width
        slots.append((layer, branch, rank, pos + 16 - 56))
        pos += 48 + 2 * rank * (rows + mode * k)
    assert pos == len(data) - 32
    actual = [tuple(map(int, line.split())) for line in run([reader, path, base]).splitlines()]
    assert actual == [(mode, pos - 56)] + sorted(slots)
    print(f"PASS {path.name}, mode={mode}, {len(slots)} C++ slots and gain offsets")


def convert(source, dest, *options, reject=False):
    cmd = [sys.executable, "-ISB", CONVERTER, source, dest, *options]
    if reject:
        before = dest.read_bytes()
        result = subprocess.run(cmd, text=True, capture_output=True)
        assert result.returncode == 2 and "error:" in result.stderr and dest.read_bytes() == before
        return
    return run(cmd)


def thinkingless(work):
    dest = work / "roundtrip.patch"
    patch = THINKINGLESS.read_bytes()
    base = patch[24:56].hex()
    if not ADAPTER.exists() or not FIDELITY.exists():
        pos = 56
        for li in [*range(3, 40, 4), 51]:
            layer, branch, rank, k, *gains = struct.unpack_from("<4I8f", patch, pos)
            assert (layer, branch, rank, k) == (li, 2 if li == 51 else 0, 1, 6656 if li == 51 else 4096)
            assert gains == [1.] + [0.] * 7
            rows = 4096 if li == 51 else 6656
            pos += 48 + 2 * rank * (rows + k)
        assert pos == len(patch) - 32
        print("PASS Thinkingless patch structure (11 slots); SKIP optional hf_adapter roundtrip")
        return
    opts = ("--alpha", "1", "--base-sha256", base, "--verify-fidelity")
    assert "PASS 11/11" in convert(ADAPTER, dest, *opts, FIDELITY)
    assert dest.read_bytes() == patch
    # Independent check of each rank-1 column and row, including signs and
    # original order. Norms alone cannot detect a permutation or sign flip.
    raw = ADAPTER.read_bytes()
    start = 8 + struct.unpack_from("<Q", raw)[0]
    tensors = json.loads(raw[8:start])
    pos, rounded = 56, 0
    for li in [*range(3, 40, 4), 51]:
        layer, branch, rank, k, *gains = struct.unpack_from("<4I8f", patch, pos)
        assert (layer, branch, rank, k) == (li, 2 if li == 51 else 0, 1, 6656 if li == 51 else 4096)
        assert gains == [1.] + [0.] * 7
        proj = "gate_proj" if li == 51 else "o_proj"
        pos += 48
        for side in "BA":
            key = f"base_model.model.language_model.layers.{li}.self_attn.{proj}.lora_{side}.weight"
            a, b = tensors.pop(key)["data_offsets"]
            for word, in struct.iter_unpack("<2s", raw[start+a:start+b]):
                value, = struct.unpack("<f", b"\0\0" + word)
                assert patch[pos:pos+2] == struct.pack("<e", value)
                rounded += struct.unpack_from("<e", patch, pos)[0] != value
                pos += 2
    assert not tensors and pos == len(patch) - 32
    refs = json.loads(FIDELITY.read_bytes())
    bad = work / "bad.json"
    refs[next(iter(refs))]["frob"] += 0.1
    bad.write_text(json.dumps(refs))
    convert(ADAPTER, dest, *opts, bad, reject=True)
    refs.pop(next(iter(refs)))
    bad.write_text(json.dumps(refs))
    convert(ADAPTER, dest, *opts, bad, reject=True)
    print(f"PASS Thinkingless regenerated, all 118272 factors checked ({rounded} rounded), 2 bad references rejected")


def synthetic(work, reader, base):
    path, dest = work / "adapter_model.safetensors", work / "synthetic.patch"
    config = work / "adapter_config.json"
    config.write_text('{"peft_type":"LORA","r":2,"lora_alpha":3.5}')
    header, data = {"__metadata__": {"format": "pt"}}, bytearray()
    expected = bytearray()
    for b, module in enumerate(("self_attn.o_proj", "mlp.down_proj", "self_attn.gate_proj")):
        rows, k = SHAPES[b]
        expected += struct.pack("<4I8f", 1, b, 2, k, 1.75, 1.75, *([0.] * 6))
        for side, shape in (("B", [rows, 2]), ("A", [2, k])):
            values = [((j % 43) - 21) / 32 for j in range(shape[0]*shape[1])]
            start = len(data)
            if b == 2:
                data += b"".join(struct.pack("<f", v)[2:] for v in values)
            else:
                data += struct.pack(f"<{len(values)}{'e' if b == 0 else 'f'}", *values)
            order = [values[0::2], values[1::2]] if side == "B" else [values]
            for row in order:
                expected += struct.pack(f"<{len(row)}e", *row)
            key = f"base_model.model.model.layers.1.{module}.lora_{side}.default.weight"
            header[key] = dict(dtype=["F16", "F32", "BF16"][b], shape=shape, data_offsets=[start, len(data)])

    def write(tensors, blob):
        encoded = json.dumps(tensors).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)

    write(header, data)
    convert(path, dest, "--base", base)
    assert dest.read_bytes()[56:-32] == expected
    check_reader(reader, dest, base)
    convert(path, path, "--base", base, reject=True)
    convert(path, base, "--base", base, reject=True)
    config.write_text('{"r":8,"lora_alpha":1}')
    convert(path, dest, "--base", base, reject=True)
    config.write_text('{"use_rslora":true,"lora_alpha":1}')
    convert(path, dest, "--base", base, reject=True)
    config.unlink()
    convert(path, dest, "--base", base, reject=True)
    opts = ("--base", base, "--alpha", "1")
    key = next(name for name in header if "o_proj" in name)
    bad = {**header, key: {**header[key], "shape": [4096, 2]}}
    for tensors, blob in [(bad, data), (header, data[:-1]), (header, b"\x00\x7c" + data[2:]),
                          ({**header, "other.weight": {}}, data),
                          ({k: v for k, v in header.items() if k != key}, data)]:
        write(tensors, blob)
        convert(path, dest, *opts, reject=True)
    print("PASS rank-2 transpose, gains, F16/F32/BF16, 8 invalid PEFT inputs and 2 path collisions rejected")


def limits(work, reader, base):
    dest = work / "limits.patch"
    digest = sha256(base.read_bytes()).digest()

    def write(body, mode=1, count=1):
        data = struct.pack("<8s4I32s", b"GLMDLT01", 6656, 52, mode, count, digest) + body
        dest.write_bytes(data + sha256(data).digest())

    def record(layer=51, b=2, r=1, k=6656):
        return struct.pack("<4I8f", layer, b, r, k, *[float(j < r) for j in range(8)])

    # Original two-branch files, including residual files without a gate.
    for mode in (0, 1):
        write(b"".join(record(51, b, 8, k) + bytes(16*(rows + mode*k))
                       for b, (rows, k) in enumerate(SHAPES[:2])), mode, 2)
        check_reader(reader, dest, base)
    # Largest legal file and slot count. Also cross the old 104-slot bound.
    write(b"".join(record(li, b, 8, k) + bytes(16*(rows+k))
                   for li in range(52) for b, (rows, k) in enumerate(SHAPES)), count=156)
    check_reader(reader, dest, base)
    body = record() + bytes(2*(4096+6656))
    for bad in (record(layer=52), record(b=3), record(r=0), record(r=9), record(k=4096)):
        write(bad + body[48:])
        run([reader, dest, base], "invalid layer")
    for mode, count, payload, reason in [
            (0, 1, record() + bytes(2*4096), "requires residual"),
            (2, 1, body, "invalid sidecar header"), (1, 157, body, "invalid sidecar header"),
            (1, 2, body * 2, "duplicate"), (1, 1, body[:-2], "truncated factors"),
            (1, 1, body + b"x", "trailing data"), (1, 1, body[:-2] + b"\x00\x7c", "nonfinite"),
            (1, 1, body[:16] + bytes(4) + body[20:], "invalid gain")]:
        write(payload, mode, count)
        run([reader, dest, base], reason)
    write(body)
    run([reader, dest, dest], "wrong Base")
    dest.write_bytes(dest.read_bytes()[:-1] + bytes([dest.read_bytes()[-1] ^ 1]))
    run([reader, dest, base], "checksum")
    print("PASS C++ loader rejected 15 invalid inputs, including projection-mode gate and wrong base")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        work = Path(tmp)
        reader = compile_reader(work)
        base = work / "base"
        base.write_bytes(b"GLMDLT01 test fixture")
        thinkingless(work)
        synthetic(work, reader, base)
        limits(work, reader, base)
        if args.legacy:
            model = json.loads((ROOT / "models.config.json").read_bytes())["models"][0]["model"]
            for path in sorted((ROOT / "patches").rglob("*.patch")):
                if path != THINKINGLESS:
                    check_reader(reader, path, model)

