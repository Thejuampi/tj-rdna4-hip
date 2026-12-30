"""Convert a Muse Glimmer 1.5 PEFT LoRA to a residual GLMDLT01 sidecar.

Only the Python standard library is needed. By default the base digest is
computed from the first GGUF in this checkout's models.config.json. Supply
--base or a trusted --base-sha256 to choose another base explicitly.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


H, Q_DIM, INTER, LAYERS = 6656, 4096, 19968, 52
# GLMDLT01 branch, output rows, input width
TARGETS = {
    "self_attn.o_proj": (0, H, Q_DIM),
    "mlp.down_proj": (1, H, INTER),
    "self_attn.gate_proj": (2, Q_DIM, H),
}
SITE = r"(?:^|\.)layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj|self_attn\.gate_proj)"
FACTOR = re.compile(SITE + r"\.lora_([AB])(?:\.([^.]+))?\.weight\Z")
REFERENCE = re.compile(SITE + r"\.weight\Z")
DTYPES = {"BF16": "H", "F16": "e", "F32": "f", "FP16": "e", "FP32": "f"}
HEADER = struct.Struct("<8s4I32s")
RECORD = struct.Struct("<4I8f")
TOLERANCE = 5e-3


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be a JSON object")
    return obj


def base_digest(path, digest):
    if digest is not None:
        if not re.fullmatch("[0-9a-fA-F]{64}", digest):
            raise ValueError("--base-sha256 must contain 64 hex digits")
        return bytes.fromhex(digest)
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            sha.update(block)
    return sha.digest()


def scaling(config, alpha):
    cfg = read_json(config) if config else {}
    unsupported = ("use_dora", "use_rslora", "fan_in_fan_out", "alpha_pattern",
                   "rank_pattern", "modules_to_save", "lora_bias", "alora_invocation_tokens")
    if (cfg.get("peft_type", "LORA") != "LORA" or cfg.get("bias", "none") != "none"
            or any(cfg.get(key) for key in unsupported)):
        raise ValueError("expected linear LoRA with alpha/r scaling and no bias or per-site overrides")
    if alpha is None:
        alpha = cfg.get("lora_alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha == 0:
        raise ValueError("specify a finite nonzero --alpha or adapter_config.json lora_alpha")
    rank = cfg.get("r")
    if rank is not None and (type(rank) is not int or not 1 <= rank <= 8):
        raise ValueError("adapter_config.json r must be in 1..8")
    return alpha, rank


def read_sites(f, configured_rank):
    header_size, = struct.unpack("<Q", f.read(8))
    if not 2 <= header_size <= 16 << 20:
        raise ValueError("invalid safetensors header length")
    header = json.loads(f.read(header_size), object_pairs_hook=unique_object)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    start = 8 + header_size
    sites, intervals = {}, []
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        match = FACTOR.search(name)
        if not match or not isinstance(desc, dict):
            raise ValueError(f"unsupported tensor {name}")
        layer, target, side, adapter = match.groups()
        layer = int(layer)
        branch, rows, k = TARGETS[target]
        shape, offsets = desc.get("shape"), desc.get("data_offsets")
        fmt = DTYPES.get(desc.get("dtype"))
        if not fmt or layer >= LAYERS or any(
                not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
                for pair in (shape, offsets)):
            raise ValueError(f"invalid layer, dtype, shape or offsets for {name}")
        rank = shape[0 if side == "A" else 1]
        if (not 1 <= rank <= 8 or (configured_rank is not None and rank != configured_rank)
                or shape != ([rank, k] if side == "A" else [rows, rank])):
            raise ValueError(f"unexpected rank or shape for {name}: {shape}")
        lo, hi = offsets
        size = math.prod(shape) * struct.calcsize("<" + fmt)
        if hi - lo != size:
            raise ValueError(f"wrong byte count for {name}")
        intervals.append((lo, hi))
        site = sites.setdefault((layer, branch), {})
        if side in site:
            raise ValueError(f"duplicate LoRA factor for {name}")
        site[side] = (rank, adapter, fmt, start + lo, size)
    end = 0
    for lo, hi in sorted(intervals):
        if lo != end:
            raise ValueError("overlapping or non-contiguous safetensors data")
        end = hi
    if not sites or f.seek(0, 2) != start + end:
        raise ValueError("empty, truncated or oversized safetensors file")
    for key, pair in sites.items():
        if set(pair) != {"A", "B"} or pair["A"][:2] != pair["B"][:2]:
            raise ValueError(f"missing or mismatched A/B pair at {key}")
    return sites


def read_values(f, desc):
    _, _, fmt, pos, size = desc
    f.seek(pos)
    data = f.read(size)
    count = size // struct.calcsize("<" + fmt)
    values = struct.unpack(f"<{count}{fmt}", data)
    if fmt == "H":
        values = [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in values]
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite LoRA factor")
    return values


def convert(path, alpha, rank, digest):
    with path.open("rb") as f:
        sites = read_sites(f, rank)
        data = bytearray(HEADER.pack(b"GLMDLT01", H, LAYERS, 1, len(sites), digest))
        for (layer, branch), pair in sorted(sites.items()):
            a, b = read_values(f, pair["A"]), read_values(f, pair["B"])
            r = pair["A"][0]
            gain, = struct.unpack("<f", struct.pack("<f", alpha / r))
            if not math.isfinite(gain) or not gain:
                raise ValueError("invalid FP32 alpha/r")
            data += RECORD.pack(layer, branch, r, len(a) // r, *([gain] * r + [0.] * (8 - r)))
            # PEFT stores B[rows,r]. The kernel needs contiguous columns,
            # followed by the original row-major A[r,k].
            for j in range(r):
                data += struct.pack(f"<{len(b) // r}e", *b[j::r])
            data += struct.pack(f"<{len(a)}e", *a)
    data += hashlib.sha256(data).digest()
    return data


def norms(left, right, gains):
    if len(gains) == 1:
        # For an outer product these identities are exact. No dense allocation.
        b, a, scale = left[0], right[0], abs(gains[0])
        return (scale * math.hypot(*b) * math.hypot(*a),
                scale * max(map(abs, b)) * max(map(abs, a)))
    # For higher ranks the maximum must include cross-term cancellation.
    columns = list(zip(*right))
    squares, peak = [], 0.
    for row in zip(*left):
        coeff = [v * g for v, g in zip(row, gains)]
        values = [math.fsum(x * y for x, y in zip(coeff, col)) for col in columns]
        squares.append(math.fsum(v * v for v in values))
        peak = max(peak, max(map(abs, values)))
    return math.sqrt(math.fsum(squares)), peak


def verify_fidelity(data, path):
    # Read back the serialized gains and FP16 factors, including any rounding.
    refs = {}
    for name, ref in read_json(path).items():
        match = REFERENCE.search(name)
        if not match or not isinstance(ref, dict):
            raise ValueError(f"invalid fidelity target {name}")
        layer, target = match.groups()
        branch, rows, k = TARGETS[target]
        key = (int(layer), branch)
        if key in refs:
            raise ValueError(f"duplicate fidelity target {name}")
        refs[key] = (target, rows, k, ref)
    count = HEADER.unpack_from(data)[4]
    pos = HEADER.size
    worst_frob = worst_max = 0.
    for _ in range(count):
        layer, branch, r, k, *gains = RECORD.unpack_from(data, pos)
        pos += RECORD.size
        if (layer, branch) not in refs:
            raise ValueError(f"missing fidelity reference for layer {layer}, branch {branch}")
        target, rows, width, ref = refs.pop((layer, branch))
        if k != width:
            raise ValueError(f"wrong input width at layer {layer} {target}")
        left = [struct.unpack_from(f"<{rows}e", data, pos + 2*j*rows) for j in range(r)]
        pos += 2*r*rows
        right = [struct.unpack_from(f"<{k}e", data, pos + 2*j*k) for j in range(r)]
        pos += 2*r*k
        frob, peak = norms(left, right, gains[:r])
        df, dm = abs(frob - ref["frob"]), abs(peak - ref["max_abs"])
        print(f"{layer:2} {target:20} frob={frob:.9f} max_abs={peak:.9f} errors={df:.9f}/{dm:.9f}")
        if not (df < TOLERANCE and dm < TOLERANCE):
            raise ValueError(f"fidelity mismatch at layer {layer} {target}")
        worst_frob, worst_max = max(worst_frob, df), max(worst_max, dm)
    if refs or pos != len(data) - 32:
        raise ValueError("patch and fidelity targets differ")
    print(f"PASS {count}/{count} matrices, worst absolute errors {worst_frob:.9f}/{worst_max:.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="PEFT adapter_model.safetensors")
    parser.add_argument("output", type=Path, help="destination .patch")
    parser.add_argument("--config", "--adapter-config", type=Path,
                        help="defaults to adapter_config.json next to the adapter")
    parser.add_argument("--alpha", type=float, help="override lora_alpha (gain = alpha/r)")
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--base", type=Path, help="base GGUF to hash")
    base.add_argument("--base-sha256", help="known base GGUF SHA-256")
    parser.add_argument("--verify-fidelity", type=Path, help="check every target before writing the patch")
    args = parser.parse_args()
    try:
        sibling = args.adapter.with_name("adapter_config.json")
        if not args.config and sibling.exists():
            args.config = sibling
        alpha, rank = scaling(args.config, args.alpha)
        if not args.base and args.base_sha256 is None:
            root = Path(__file__).resolve().parents[1]
            args.base = root / read_json(root / "models.config.json")["models"][0]["model"]
        if args.output.exists():
            for source in (args.adapter, args.config, args.base, args.verify_fidelity):
                if source and args.output.samefile(source):
                    raise ValueError(f"output would overwrite an input: {source}")
        digest = base_digest(args.base, args.base_sha256)
        data = convert(args.adapter, alpha, rank, digest)
        if args.verify_fidelity:
            verify_fidelity(data, args.verify_fidelity)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
        print(f"{args.output} ({len(data)} bytes) SHA-256 {hashlib.sha256(data).hexdigest()}")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
