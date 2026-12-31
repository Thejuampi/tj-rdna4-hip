"""Build and run the proposal arithmetic replay. No HIP headers, library or driver."""
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import runpy


root = Path(__file__).resolve().parents[1]
src = root / 'src'
kernels = src / 'kernels'
build = root / 'build'
build.mkdir(exist_ok=True)
draft = (kernels / 'draft_fast.hip').read_text(encoding='utf-8')
ggml = (kernels / 'ggml_kernels.hip').read_text(encoding='utf-8')
raw = (kernels / 'raw_decode.hip').read_text(encoding='utf-8')


def section(source, begin, end):
    start = source.index(begin)
    return source[start:source.index(end, start)]


# Materialize each K256 bank separately so serial host lanes can replay
# the producer and consumer passes. Real WMMA operands cross the host shim.
code = '\n'.join([
    'namespace ggml_hip {',
    section(ggml, '__device__ __forceinline__ float iq4nl_val_alu(', '// Coalesced wave32'),
    section(ggml, 'template <bool Stream = false>\n__device__ __forceinline__ uint16_t rd_u16_r16(',
            '// Per-type LDS'),
    section(ggml, '__device__ __forceinline__ half2v magic_pair(', '\n}').rstrip() + '\n}',
    '}',
    section(raw, 'namespace raw_pick {', 'template<bool Final>'),
    'template<bool Final> void reduce(Pick, Pick*, int*, float*); }',
    section(draft, 'namespace draft_fast {', '// All DFlash row counts'),
    section(draft, 'namespace draft_fast {\n// Proposal only', '// Injection above T16'),
    'namespace draft_fast {',
    section(draft, '__device__ __forceinline__ float sum(', '} // namespace draft_fast'),
    '}',
    section(draft, 'namespace draft_fast {\n// Both injection', 'extern "C" __global__ void draft_sum_rope'),
    section(draft, 'namespace draft_fast {\nusing Half4', '__device__ __forceinline__ __attribute__((convergent)) float reduce_dot'),
    'inline float reduce_dot(float v) { return cpu_dot(v); }',
    section(draft, '__device__ __forceinline__ void step(', '// Only tokens 1..15'),
    draft[draft.index('namespace draft_fast {\nconstexpr int vocab'):],
])
pair = (kernels / 'draft_pair.hip').read_text(encoding='utf-8')
pair = pair.replace('Bank tile[2]', 'Bank tile[78]').replace('Bank (&tile)[2]', 'Bank (&tile)[78]')
pair = pair.replace('tile[sb & 1]', 'tile[sb]')
assert pair.count('auto& bank = tile[sb]') == 2
code += '\n' + pair
# GPU instruction scheduling directives do not apply to the serial WMMA shim.
code = '\n'.join(line for line in code.splitlines() if not line.strip().startswith('#pragma unroll'))
code = code.replace('Tile tile[2]', 'Tile tile[78]').replace('tile[sb & 1]', 'tile[sb]').replace('tile[sb&1]', 'tile[sb]')
assert code.count('Tile tile[78]') == 3 and code.count('auto& bank = tile[sb]') == 5
code = code.replace('asm volatile("" : "+v"(y));', '')
# Replay both halves of the packed V multiply (rounded before addition).
code, count = re.subn(r'asm\("v_fma_mix_f32 %0, %1, %2, neg\(0\) op_sel:\[0,([01]),0\] '
                      r'op_sel_hi:\[0,1,0\]"\s*: "=v"\((lo|hi)\) : "v"\(b\), "v"\(word\)\);',
                      r'\2 = b * float(__builtin_bit_cast(half2v, word)[\1]);', code)
assert count == 2
store = 'out[blockIdx.x*256 + threadIdx.x] = (_Float16)'
assert code.count(store) == 1
code = code.replace(store, store + '(merged[blockIdx.x*256 + threadIdx.x] = ') \
           .replace('(zz > 0.f ? yy/zz : 0.f);', '(zz > 0.f ? yy/zz : 0.f));')
compiler = os.environ.get('RDNA4_HOST_CXX') or (Path(os.environ['LOCALAPPDATA']) /
    'Programs/Python/Python315/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin/clang++.exe')
model = json.loads((root / 'models.config.json').read_text(encoding='utf-8'))['models'][0]
with tempfile.TemporaryDirectory(dir=build) as directory:
    work = Path(directory)
    # Reuse the production decode replay's exact shuffle and LDS simulation.
    decode = runpy.run_path(str(root / 'tests/test_decode_cpu.py'))
    host = (root / 'tests/replay_attention.cpp').read_text(encoding='utf-8').split('struct Cache {')[0]
    (work / 'writer_host.inc').write_text(host, encoding='utf-8')
    body = re.sub(r'__shared__ (alignas\(\d+\))', r'\1 __shared__', decode['attention']())
    body = re.sub(r'asm(?: volatile)?\(""[^;]*\);', '(void)0;', body)
    (work / 'decode.inc').write_text(body, encoding='utf-8')
    writer = work / 'replay_writers.exe'
    subprocess.run([compiler, '--target=x86_64-pc-windows-msvc', '-std=c++20', '-O3',
                    '-march=native', '-ffp-contract=off', '-DBATCH2_WRITERS', '-Werror',
                    '-I', work, '-I', src, '-I', kernels, '-I', root / 'tests',
                    root / 'tests/replay_batch2.cpp', '-o', writer],
                   env=dict(os.environ, TEMP=directory, TMP=directory), check=True)
    subprocess.run([writer], check=True)
    (work / 'draft_replay.inc').write_text(code, encoding='utf-8')
    exe = work / 'replay_draft_fast.exe'
    subprocess.run([compiler, '--target=x86_64-pc-windows-msvc', '-std=c++20', '-O3',
                    '-march=native', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror',
                    '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-I', work, '-I', src,
                    root / 'tests/replay_draft_fast.cpp', src / 'gguf_reader.cpp', '-o', exe],
                   env=dict(os.environ, TEMP=directory, TMP=directory), check=True)
    subprocess.run([exe, model['model'], model['draft']], check=True)
