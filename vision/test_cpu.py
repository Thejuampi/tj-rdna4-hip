"""CPU ABI regression test. Pass --projector for an additional metadata-only probe."""
import argparse
import ctypes as ct
from math import isfinite, prod
from pathlib import Path
import struct
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
U, I, Q, P = ct.c_uint32, ct.c_int32, ct.c_uint64, ct.c_void_p
IP, FP = ct.POINTER(I), ct.POINTER(ct.c_float)


class Bytes(ct.Structure):
    _fields_ = [('data', P), ('size', Q)]


class Part(ct.Structure):
    _fields_ = [('kind', U), ('bytes', Bytes)]


class Chunk(ct.Structure):
    _fields_ = [(n, U) for n in ('kind', 'flags', 'rows', 'advance', 'image')] + [('ids', IP), ('n', U)]


class Memory(ct.Structure):
    _fields_ = [('local', Q), ('nonlocal_', Q), ('host', Q)]


class Info(ct.Structure):
    _fields_ = [('width', U), ('caps', U), ('device', U), ('name', ct.c_char * 64),
                ('marker', ct.c_char * 32), ('weights', Memory), ('peak', Memory), ('total', Memory)]


class Error(ct.Structure):
    _fields_ = [('code', I), ('phase', U), ('need', Q), ('have', Q), ('message', ct.c_char * 512)]


Tokenize = ct.CFUNCTYPE(I, P, Bytes, U, IP, U, ct.POINTER(U))
Lookup = ct.CFUNCTYPE(I, P, Bytes)


class Config(ct.Structure):
    _fields_ = [('size', U), ('device', U), ('path', ct.c_char_p), ('min', I), ('max', I), ('threads', U),
                ('images', U), ('pixels', Q), ('limit', Q), ('width', U), ('vocab', U), ('rope', U), ('caps', U),
                ('luid', ct.c_ubyte * 8), ('has_luid', U), ('mask', U), ('user', P), ('tokenize', Tokenize),
                ('lookup', Lookup)]


class API(ct.Structure):
    _fields_ = [('version', U), ('size', U), ('probe', ct.CFUNCTYPE(I, P, P, P, P)),
                ('activate', ct.CFUNCTYPE(I, P, P)), ('prepare', ct.CFUNCTYPE(I, P, P, U, P, P, P)),
                ('encode', ct.CFUNCTYPE(I, P, U, P, P, P)), ('clear', ct.CFUNCTYPE(None, P)),
                ('destroy', ct.CFUNCTYPE(None, P))]


@Tokenize
def tokenize(user, text, flags, dst, capacity, count):
    ids = list(ct.string_at(text.data, text.size))
    if flags != 1 or (dst and capacity != len(ids)):
        return 7
    count[0] = len(ids)
    if dst:
        for i, token in enumerate(ids):
            dst[i] = token
    return 0


@Lookup
def lookup(user, piece):
    return -1


def fixture(path, slabs, tiled=False, layers=2):
    def string(s):
        data = s.encode()
        return struct.pack('<Q', len(data)) + data

    kv, tensors, data = [], [], bytearray()

    def field(name, t, value):
        kv.append(string(name) + struct.pack('<I', t) + value)

    field('general.architecture', 8, string('clip'))
    field('clip.has_vision_encoder', 7, b'\x01')
    name = 'mlp' if tiled else ('muse-glimmer-1.5' if slabs else 'muse-glimmer')
    field('clip.vision.projector_type', 8, string(name))
    if tiled:
        field('clip.vision.image_grid_pinpoints', 9, struct.pack('<IQii', 5, 2, 32, 16))
    for key, val in [('image_size', 16), ('patch_size', 4), ('spatial_merge_size', 2), ('embedding_length', 64),
                     ('feed_forward_length', 128), ('block_count', layers), ('attention.head_count', 1), ('projection_dim', 32)]:
        field('clip.vision.' + key, 4, struct.pack('<I', val))
    field('clip.vision.attention.layer_norm_epsilon', 6, struct.pack('<f', 1e-5))
    for key in ('image_mean', 'image_std'):
        field('clip.vision.' + key, 9, struct.pack('<IQfff', 6, 3, 0.5, 0.5, 0.5))

    def tensor(name, shape, values=None):
        tensors.append(string(name) + struct.pack('<I' + 'Q' * len(shape) + 'IQ', len(shape), *shape, 0, len(data)))
        n = prod(shape)
        if values is None:
            values = [((i * 17 + i // 64) % 31 - 15) / 512 for i in range(n)]
        data.extend(struct.pack('<' + str(n) + 'f', *values))
        data.extend(bytes(-len(data) % 32))

    # Distinct spatial filters. Dropping either slab changes the normalized output.
    a = [(i % 13 - 6) / 64 for i in range(4 * 4 * 3 * 64)]
    b = [((i * 7) % 19 - 9) / 128 for i in range(len(a))]
    tensor('v.patch_embd.weight', [4, 4, 3, 64], a if slabs else [x+y for x, y in zip(a, b)])
    if slabs:
        tensor('v.patch_embd.weight.1', [4, 4, 3, 64], b)
    tensor('v.position_embd.weight', [64, 16])
    for layer in range(layers):
        for op in ('attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn_up', 'ffn_down'):
            shape = {'ffn_up': [64, 128], 'ffn_down': [128, 64]}.get(op, [64, 64])
            tensor(f'v.blk.{layer}.{op}.weight', shape)
        for op in ('ln1', 'ln2'):
            tensor(f'v.blk.{layer}.{op}.weight', [64], [1.] * 64)
    if tiled:
        for i, shape in [(0, [64, 64]), (2, [64, 32])]:
            tensor(f'mm.{i}.weight', shape)
            tensor(f'mm.{i}.bias', [shape[1]])
    else:
        for i, shape in enumerate(([256, 64], [64, 64], [64, 32])):
            tensor(f'mm.{i}.weight', shape)
    header = struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(kv)) + b''.join(kv + tensors)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def png(w, h):
    def block(kind, value):
        return struct.pack('>I', len(value)) + kind + value + struct.pack('>I', zlib.crc32(kind + value))
    raw = b''.join(b'\x00' + bytes((x + y * 13) % 256 for x in range(w * 3)) for y in range(h))
    return (b'\x89PNG\r\n\x1a\n' + block(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            block(b'IDAT', zlib.compress(raw)) + block(b'IEND', b''))


def run(api, path, real=False, rope=0, tiled=False):
    cfg = Config(ct.sizeof(Config), 1, str(path).encode(), 1, 1024 if real else (48 if tiled else 16), 2, 2, 16777216 if real else 4096,
                 16777216 if real else 4096, 6656 if real else 32, 256, rope, int(bool(rope)),
                 (ct.c_ubyte * 8)(), 0, 0, None, tokenize, lookup)
    info, err, ctx = Info(), Error(), P()

    def expect(code, wanted=0):
        assert code == wanted and err.code == wanted, (code, err.phase, err.message, err.need, err.have)

    def probe():
        return api.probe(ct.byref(cfg), ct.byref(ctx), ct.byref(info), ct.byref(err))

    cfg.device = 2
    expect(probe(), 4)  # Missing identity, rejected before Vulkan initialization.
    assert not ctx
    cfg.device = 1
    if rope:
        cfg.caps = 0
        expect(probe())
        try:
            assert info.caps == 1
            expect(api.activate(ctx, ct.byref(err)), 8)
        finally:
            api.destroy(ctx)
        cfg.caps = 1
    cfg.width += 1
    expect(probe(), 8)
    assert not ctx
    cfg.width -= 1
    expect(probe())
    try:
        assert info.width == cfg.width and info.device == 1 and info.marker == b'<__media__>'
        assert info.weights.host and not info.total.local and not info.total.nonlocal_
        assert info.total.host == info.weights.host + info.peak.host
        print(f'{info.name.decode()} width={info.width} caps={info.caps} CPU weights={info.weights.host} '
              f'compute_peak={info.peak.host} total_peak={info.total.host}', flush=True)
        if real:
            assert info.name == b'muse-glimmer-1.5'
            # Compact IQ4_XS and Q8_0 store the same layers at different
            # widths. Account for the GGUF header and tensor alignment.
            assert abs(info.weights.host - path.stat().st_size) < 1024 * 1024
            return
        out, count = ct.POINTER(Chunk)(), U()

        def prepare(parts):
            bufs = [ct.create_string_buffer(s) for _, s in parts]
            raw = (Part * len(parts))(*(Part(k, Bytes(ct.addressof(b), len(s))) for (k, s), b in zip(parts, bufs)))
            return api.prepare(ctx, raw, len(raw), ct.byref(out), ct.byref(count), ct.byref(err))

        expect(prepare([]), 2)
        expect(api.activate(ctx, ct.byref(err)))
        if tiled:
            expect(prepare([(2, png(32, 16)), (1, b'|'), (2, png(8, 8))]))
            assert count.value == 5
            assert [out[i].kind for i in range(5)] == [2, 2, 2, 1, 2]
            for i in (0, 1, 2, 4):
                assert out[i].rows == out[i].advance == 16 and out[i].image == int(i == 4)
                floats, n = FP(), Q()
                expect(api.encode(ctx, i, ct.byref(floats), ct.byref(n), ct.byref(err)))
                assert n.value == 16 * info.width and all(map(isfinite, floats[:n.value]))
            print('UHD tiles, overview and second image passed')
            return
        valid = png(8, 8)
        for bad in (b'', b'bad image', valid[:40], valid[:-1], valid[:-1] + b'\0',
                    png(65, 65), png(8193, 1), bytes(4097)):
            expect(prepare([(2, bad)]), 6)
            assert not out and not count.value
        expect(prepare([(2, png(8, 8))] * 3), 6)
        expect(prepare([(1, b'<__media__>'), (2, png(16, 16)), (1, b'\x00'), (2, png(8, 16))]))
        assert count.value == 5 and [out[i].kind for i in range(5)] == [1, 2, 1, 2, 1]
        assert bytes(out[0].ids[:out[0].n]) == b'<__media__><|image_start|>'
        assert bytes(out[2].ids[:out[2].n]) == b'<|image_end|>\x00<|image_start|>'
        assert out[1].rows == 4 and out[3].rows == 2 and (out[1].image, out[3].image) == (0, 1)
        assert out[1].advance == (2 if rope else 4) and info.caps == int(bool(rope))
        floats, n = FP(), Q()

        def encode(i):
            return api.encode(ctx, i, ct.byref(floats), ct.byref(n), ct.byref(err))

        expect(encode(0), 1)
        result = []
        for i in (1, 3):
            expect(encode(i))
            assert n.value == out[i].rows * info.width
            result.extend(floats[:n.value])
        assert all(map(isfinite, result)) and max(map(abs, result)) > 1e-6
        api.clear(ctx)
        expect(encode(1), 1)
        assert not floats and not n.value
        return result
    finally:
        api.destroy(ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dll', type=Path)
    parser.add_argument('--projector', type=Path)
    args = parser.parse_args()
    lib = ct.CDLL(str(args.dll.resolve()), winmode=0x1100)
    get = lib.rdna4_vision_get_api
    get.argtypes = [U, U]
    get.restype = ct.POINTER(API)
    assert not get(2, 56) and not get(1, 55)
    api = get(1, ct.sizeof(API)).contents
    assert api.version == 1 and api.size == 56
    if args.projector:
        run(api, args.projector, True)
    with tempfile.TemporaryDirectory(dir=HERE / '.build') as folder:
        path = Path(folder) / 'tiny-ñ.gguf'
        fixture(path, True)
        a = run(api, path)
        run(api, path, rope=8)
        fixture(path, False)
        b = run(api, path)
        delta = max(abs(x-y) for x, y in zip(a, b))
        assert delta < 1e-5, delta
        fixture(path, True, layers=1)  # Global attention only, no sparse mask.
        run(api, path)
        fixture(path, False, tiled=True)
        run(api, path, tiled=True)
        print(f'CPU ABI, image limits, order, positions, encoding and cleanup passed. Max slab difference {delta:g}')


if __name__ == '__main__':
    main()
