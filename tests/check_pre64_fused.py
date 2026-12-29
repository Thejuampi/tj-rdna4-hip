"""Compare the fused four-wave HIP path with the eight-wave fallback on x86."""
from pathlib import Path
import json
import os
import re
import subprocess
import tempfile


root = Path(__file__).resolve().parents[1]
build = root / 'build'
build.mkdir(exist_ok=True)
hip = (root / 'src/kernels/ggml_kernels.hip').read_text(encoding='utf-8')


def cut(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def schedule(src, ns):
    # Include the actual fused entry points, including their template arguments
    # and argument order. Only strip device qualifiers, launch bounds and linkage.
    body = cut(src, 'template <int QT>\ninline constexpr bool pre64_four_wave',
               '// Keep ggml_dequant_f16_impl')
    start = src.rindex('  extern "C"', 0, src.index('ggml_gemm_pre64_direct_silu_##NAME'))
    wrappers = src[start:src.index('\n\nINST_GGML_KERNELS', start)]
    wrappers = re.sub(r'extern "C" __global__ void __launch_bounds__\([^)]*\)', 'void', wrappers)
    wrappers = wrappers.replace('ggml_hip::', '').replace('\\\n', '\n')
    if ns == 'baseline':
        # The original eight-wave route is still instantiated for other formats.
        assert wrappers.count('ggml_gemm_pre64_fused<') == 2
        wrappers = wrappers.replace('ggml_gemm_pre64_fused<', 'ggml_gemm_pre64_direct_impl<')
    functions = []
    for name, qt in [('IQ3_XXS', 18), ('IQ3_S', 21), ('IQ2_S', 22)]:
        if not re.search(rf'INST_GGML_KERNELS\({name},\s*{qt}\)', src):
            raise ValueError(f'wrong quantization tag for {name}')
        functions.append(wrappers.replace('##NAME', name).replace('QT', str(qt)))
    return 'namespace ' + ns + ' {\n' + body + '\n'.join(functions) + '\n}\n'


parts = [
    cut(hip, '// Bytes per 256-element', '__device__ __forceinline__ float iq4nl_val_alu'),
    cut(hip, '__device__ __forceinline__ float iq4nl_val_alu(', '// Coalesced wave32'),
    cut(hip, '// IQ2_S (type 22)', '// IQ1_S (type 19)'),
    cut(hip, '// Lane-major formats use', '// Lane-major readers here'),
    cut(hip, '__device__ __forceinline__ half8 floats_to_half8', '// Decode shares only'),
    cut(hip, 'enum class Pre64Out', 'template <int QT>\ninline constexpr bool pre64_four_wave'),
    cut(hip, 'struct Packed256Fragment', '} // namespace ggml_hip'),
    schedule(hip, 'baseline'),
    schedule(hip, 'candidate'),
]
src = '\n'.join(parts).replace('__shared__ alignas(16)', 'alignas(16) static')
src = src.replace('asm("" : "+v"(off));', '')  # opaque offset, no instructions
# A prefill kernel must never enter the decode-only MIX branches.
src, n = re.subn(r'asm\("v_fma_mix_f32[^;]+;', 'std::abort();', src)
if n != 6 or 'asm(' in src:
    raise ValueError('unexpected inline assembly')
src = re.sub(r'^[ \t]*#pragma unroll.*?$', '', src, flags=re.M)
sdk = Path(os.environ['LOCALAPPDATA']) / 'Programs/Python/Python315/Lib/site-packages/_rocm_sdk_core'
cc = os.environ.get('RDNA4_HOST_CXX', sdk / 'lib/llvm/bin/clang++.exe')
model = json.loads((root / 'models.config.json').read_text())['models'][0]['model']
with tempfile.TemporaryDirectory(dir=build) as tmp:
    temp = Path(tmp)
    (temp / 'pre64_fused.inc').write_text(src, encoding='utf-8')
    exe = temp / 'check_pre64_fused.exe'
    subprocess.run([cc, '--target=x86_64-pc-windows-msvc', '-std=c++20', '-O2', '-march=native',
                    '-ffp-contract=off', '-fno-strict-aliasing', '-Werror', '-I', temp, '-I', 'src',
                    '-I', 'src/kernels', 'tests/check_pre64_fused.cpp', 'src/gguf_reader.cpp', '-o', exe],
                   cwd=root, env=dict(os.environ, TEMP=str(temp), TMP=str(temp)), check=True)
    subprocess.run([exe, model], cwd=root, check=True)
