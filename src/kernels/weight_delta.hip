#include <hip/hip_runtime.h>
#include <cmath>
#include "wave_ops.hip"

// One workgroup owns one output row. Finish every dot before modifying y.
// Layout 0: left projection on y. Layouts 1/2/3: residual on the original
// gated FP32 / row-major FP16 / WMMA-packed FP16 input, respectively.
extern "C" __global__ void __launch_bounds__(256)
weight_delta(float* __restrict__ output, const void* __restrict__ input,
             const float* __restrict__ gains, int rank, int K, int layout) {
  constexpr int H = 6656;
  const int t = blockIdx.x, tid = threadIdx.x;
  const int n = layout == 0 ? H : K;
  float* y = output + t * H;
  const auto* left = reinterpret_cast<const _Float16*>(gains + 8);
  const auto* right = layout == 0 ? left : left + rank * H;
  __shared__ float partial[8][8], coeff[8];
  for (int r = 0; r < rank; ++r) {
    float dot = 0.f;
    for (int k = tid; k < n; k += 256) {
      float x;
      if (layout == 0) {
        x = y[k];
      } else if (layout == 1) {
        x = static_cast<const float*>(input)[t * K + k];
      } else {
        // Inverse of ggml_hip::packed256_fragment and the fused gate epilogue.
        int frag = ((k >> 4) * 16 + (t >> 4)) * 32 + ((k & 8) << 1) + (t & 15);
        int idx = layout == 3 ? frag * 8 + (k & 7) : t * K + k;
        x = (float)static_cast<const _Float16*>(input)[idx];
      }
      dot = fmaf((float)right[r * n + k], x, dot);
    }
    dot = wave32_sum_xor(dot);
    if ((tid & 31) == 0) partial[r][tid >> 5] = dot;
  }
  // In layout 0 each lane updates only the y elements it read itself.
  // Cross-wave dependencies are confined to partial and coeff.
  lc::lds_barrier();
  if (tid < rank) {
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += partial[tid][i];
    coeff[tid] = gains[tid] * sum;  // -alpha for projection, +sigma for residual
  }
  lc::lds_barrier();
  #pragma unroll 1
  for (int i = tid; i < H; i += 256) {
    float value = y[i];
    for (int r = 0; r < rank; ++r)
      value = fmaf((float)left[r * H + i], coeff[r], value);
    y[i] = value;
  }
}
