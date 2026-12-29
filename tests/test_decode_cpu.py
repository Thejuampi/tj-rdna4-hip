"""Compile selected production HIP functions as ordinary C++20, without HIP headers or runtime."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
src = root / 'src/kernels'
build = root / 'build'
build.mkdir(exist_ok=True)
compiler = os.environ.get('RDNA4_HOST_CXX') or (
    Path(os.environ['LOCALAPPDATA']) / 'Programs/Python/Python315/Lib/site-packages'
    / '_rocm_sdk_core/lib/llvm/bin/clang++.exe')


def portion(s, start, stop):
    a = s.index(start)
    return s[a:s.index(stop, a)]


def gemv():
    s = (src / 'ggml_kernels.hip').read_text(encoding='utf-8')
    code = (portion(s, '#include "ggml_tables.h"', '// 1. Decode1 GEMV') +
            portion(s, '// Exact bit-flip sign', '// Decode shares only') +
            portion(s, '// 1b. Coalesced Decode1', '// 2. Coalesced Verify16') +
            '}\n' + portion(s, 'extern "C" __global__ void repack_ggml_r16(', '#define INST_LANE_REPACK'))
    # Decode the actual operand selectors, including the two existing IQ2/3 sites.
    mix = (r'asm\("v_fma_mix_f32 %0, %1, %2, neg\(0\) op_sel:\[([01]),0,0\] '
           r'op_sel_hi:\[1,0,0\]"\s*: "=v"\(([^)]+)\) : "v"\(([^)]+)\), "v"\(d\)\);')
    code, n = re.subn(mix, r'\2 = (float)__builtin_bit_cast(half2v, uint32_t(\3))[\1] * d;', code)
    assert n == 4
    biased = (r'asm\("v_fma_mix_f32 %0, %1, %2, %3 op_sel:\[([01]),0,0\] '
              r'op_sel_hi:\[1,0,0\]"\s*: "=v"\(([^)]+)\) : "v"\(pair\), "v"\(d\), "v"\(bias\)\);')
    code, n = re.subn(biased, r'\2 = std::fma(float(__builtin_bit_cast(half2v, pair)[\1]), d, bias);', code)
    assert n == 2
    return code


def attention():
    main = (src / 'rdna4_kernels.hip').read_text(encoding='utf-8')
    lc = (src / 'longctx_attn.hip').read_text(encoding='utf-8')
    wave = (src / 'wave_ops.hip').read_text(encoding='utf-8')
    delta = (src / 'weight_delta.hip').read_text(encoding='utf-8')
    raw = (src / 'raw_decode.hip').read_text(encoding='utf-8')
    fused = (src / 'prefill_fused.hip').read_text(encoding='utf-8')
    return (wave[wave.index('// RMSNorm and draft'):] +
            portion(main, 'namespace raw_norm {', '// Vectorized float4 RMSNorm') +
            delta[delta.index('extern "C"'):] +
            portion(main, 'namespace r3 {', '// 3. Hadamard512') +
            portion(main, '// A split owns 16 heads.', 'extern "C" __global__') +
            portion(main, '// Pick the low or high half', '#include "longctx_attn.hip"') +
            portion(main, 'template<bool Max>\n__device__ __forceinline__ float r3_attn_reduce',
                    'template<bool Sliding>') +
            portion(lc, '#include "verify16_layout.h"', '// Defined below') +
            portion(lc, 'namespace lc {', 'extern "C" __global__ void __launch_bounds__(256, 2)\nlc_attn_ver16_fp16') +
            'namespace r3 {\n' + portion(fused, 'constexpr int splits = 13;', 'static_assert(H_DIM') + '}\n' +
            portion(fused, 'namespace r3 {\n// Verify16', '// Grid y selects K/Q') +
            portion(raw, 'namespace raw_pick {', '#include "../sample_topk.h"') +
            raw[raw.index('// Consume the ordered Q[4]'):])


def compile_run(name, code, args):
    with tempfile.TemporaryDirectory(dir=build) as folder:
        work = Path(folder)
        code = re.sub(r'__shared__ (alignas\(\d+\))', r'\1 __shared__', code)
        # Host contraction is off. Empty scheduling/rounding fences have no effect.
        code = re.sub(r'asm(?: volatile)?\(""[^;]*\);', '(void)0;', code)
        (work / 'decode.inc').write_text(code, encoding='utf-8')
        exe = work / (name + '.exe')
        cmd = [compiler, '--target=x86_64-pc-windows-msvc', '-std=c++20', '-O3',
               '-march=native', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror',
               '-DWIN32_LEAN_AND_MEAN', '-DNOMINMAX', '-I', work, '-I', src, '-I', root / 'src',
               root / 'tests' / (name + '.cpp')]
        if name == 'replay_gemv':
            cmd.append(root / 'src/gguf_reader.cpp')
        subprocess.run(cmd + ['-o', exe], env=dict(os.environ, TEMP=folder, TMP=folder), check=True)
        subprocess.run([exe, *args], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--only', choices=['gemv', 'attention'])
    args = parser.parse_args()
    if args.only != 'attention':
        model = args.model or json.loads((root / 'models.config.json').read_text())['models'][0]['model']
        compile_run('replay_gemv', gemv(), [model])
    if args.only != 'gemv':
        compile_run('replay_attention', attention(), [])
