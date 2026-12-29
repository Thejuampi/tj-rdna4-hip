"""Read AMDGPU ELF metadata from the two gfx1201 hipcc bundles, without loading HIP."""
import hashlib
from pathlib import Path
import struct
import sys

try:
    import msgpack
except ImportError:
    from pip._vendor import msgpack


def kernels(data):
    # hipcc --genco on Windows produces a Clang bundle. Parse ELF64 section headers.
    if not data.startswith(b'__CLANG_OFFLOAD_BUNDLE__'):
        raise ValueError('Expected a Clang offload bundle')
    p = 32
    for _ in range(struct.unpack_from('<Q', data, 24)[0]):
        off, size, n = struct.unpack_from('<QQQ', data, p)
        p += 24
        target = data[p:p+n]
        p += n
        if target.endswith(b'--gfx1201'):
            elf = data[off:off+size]
            break
    else:
        raise ValueError('Missing gfx1201 image')
    if elf[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H', elf, 18)[0] != 224:
        raise ValueError('Expected a little-endian AMDGPU ELF64 image')
    table, = struct.unpack_from('<Q', elf, 40)
    stride, count = struct.unpack_from('<HH', elf, 58)
    for i in range(count):
        hdr = table + i * stride
        if struct.unpack_from('<I', elf, hdr+4)[0] != 7:  # SHT_NOTE
            continue
        off, size = struct.unpack_from('<QQ', elf, hdr+24)
        end = off + size
        while off < end:
            namesz, descsz, typ = struct.unpack_from('<III', elf, off)
            off += 12
            name = elf[off:off+namesz].rstrip(b'\0')
            off += (namesz + 3) & ~3
            if name == b'AMDGPU' and typ == 32:
                metadata = msgpack.unpackb(elf[off:off+descsz], raw=False)
                if not metadata['amdhsa.target'].endswith('gfx1201'):
                    raise ValueError('Unexpected target in metadata')
                return metadata['amdhsa.kernels']
            off += (descsz + 3) & ~3
    raise ValueError('Missing NT_AMDGPU_METADATA')


def check(path):
    data = path.read_bytes()
    rows = kernels(data)
    if not rows or len({row['.name'] for row in rows}) != len(rows):
        raise ValueError('Missing or duplicate kernel records')
    vgpr = max(row['.vgpr_spill_count'] for row in rows)
    sgpr = max(row['.sgpr_spill_count'] for row in rows)
    print(f'{path.name} gfx1201: {len(rows)} kernels, max VGPR/SGPR spills {vgpr}/{sgpr}, '
          f'SHA256 {hashlib.sha256(data).hexdigest()}')
    for row in rows:
        if row['.vgpr_spill_count'] or row['.sgpr_spill_count']:
            raise ValueError(f"Register spills in {row['.name']}")


if __name__ == '__main__':
    build = Path(__file__).resolve().parents[1] / 'build'
    bundles = sys.argv[1:] or [build / 'rdna4_kernels.hsaco', build / 'weight_delta.hsaco']
    for bundle in bundles:
        check(Path(bundle))
