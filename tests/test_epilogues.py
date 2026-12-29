"""Compile only the scalar arithmetic of selected HIP functions for a host replay."""
import os
from pathlib import Path
import subprocess
import tempfile


root = Path(__file__).resolve().parents[1]
src = root / 'src' / 'kernels'
tests = root / 'tests'
build = root / 'build'
build.mkdir(exist_ok=True)


def function(source, signature):
    """Select a definition including any nested loops and lambdas."""
    start = source.index(signature)
    depth = 0
    for i in range(source.index('{', start), len(source)):
        depth += (source[i] == '{') - (source[i] == '}')
        if not depth:
            return source[start:i+1] + '\n'
    raise ValueError(f'incomplete definition of {signature}')


draft = (src / 'draft_fast.hip').read_text(encoding='utf-8')
raw = (src / 'raw_decode.hip').read_text(encoding='utf-8')
fused = (src / 'prefill_fused.hip').read_text(encoding='utf-8')
code = [
    'namespace draft_fast {',
    'using Half4 = r3::half4;',
    draft[draft.index('constexpr int nq ='):draft.index('struct Span {')],
    function(draft, '__device__ __forceinline__ float sum('),
    function(draft, '__device__ __forceinline__ void rope('),
    '}',
    function(draft, 'extern "C" __global__ void draft_sum_conv_add('),
    function(draft, 'extern "C" __global__ void draft_sum_rope('),
    function(draft, 'extern "C" __global__ void draft_sum_store('),
    'namespace r6 {',
    'using f4 = float4;',
    function(fused, 'template<int stride>\n__device__ __forceinline__ float sum26('),
    function(fused, 'template<int n>\n__device__ __forceinline__ float sum_silu('),
    '}',
    'namespace raw_norm {',
    function(raw, '__device__ __forceinline__ float squares('),
    function(raw, 'template<int T, int Splits, class Out4>'),
    '}',
    function(draft, 'extern "C" __global__ void __launch_bounds__(128)\ndraft_qkv_finish('),
    function(draft, 'extern "C" __global__ void draft_head_rms('),
]

compiler = os.environ.get('RDNA4_HOST_CXX')
if not compiler:
    compiler = (Path(os.environ['LOCALAPPDATA']) / 'Programs/Python/Python315/Lib'
                / 'site-packages/_rocm_sdk_core/lib/llvm/bin/clang++.exe')
with tempfile.TemporaryDirectory(dir=build) as directory:
    work = Path(directory)
    # The device-only register constraint forces an FP32 rounding boundary.
    # The host build already materializes float results with contraction off.
    header = '\n'.join(code).replace('asm volatile("" : "+v"(y));', '')
    (work / 'epilogues.inc').write_text(header, encoding='utf-8')
    exe = work / 'replay_epilogues.exe'
    subprocess.run([compiler, '--target=x86_64-pc-windows-msvc', '-std=c++20', '-O3',
                    '-march=native', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror',
                    '-I', work, tests / 'replay_epilogues.cpp', '-o', exe],
                   env=dict(os.environ, TEMP=directory, TMP=directory), check=True)
    subprocess.run([exe], check=True)
