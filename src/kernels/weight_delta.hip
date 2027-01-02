#include <hip/hip_runtime.h>
#include <cmath>
#include "wave_ops.hip"

// One workgroup owns one output row. Finish every dot before modifying y.
// Layout 0: left projection on y. Layouts 1/2/3: residual on the original
// FP32 / row-major FP16 / WMMA-packed FP16 input, respectively.
extern "C" __global__ void __launch_bounds__(256)
weight_delta(float* __restrict__ output, const void* __restrict__ input,
             const float* __restrict__ gains, int rank, int K, int layout, int rows) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int n = layout == 0 ? rows : K;
  float* y = output + t * rows;
  const auto* left = reinterpret_cast<const _Float16*>(gains + 8);
  const auto* right = layout == 0 ? left : left + rank * rows;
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
  for (int i = tid; i < rows; i += 256) {
    float value = y[i];
    for (int r = 0; r < rank; ++r)
      value = fmaf((float)left[r * rows + i], coeff[r], value);
    y[i] = value;
  }
}

// Fused sum_partials (4 splits) + weight_delta.
// Preserves sum_partials' exact split-0 initialization and ordered FP32 adds.
extern "C" __global__ void __launch_bounds__(256)
weight_delta_split4(float* __restrict__ output, const float* __restrict__ part,
                    const void* __restrict__ input, const float* __restrict__ gains,
                    int rank, int K, int layout, int rows, int T) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const size_t plane = size_t(T) * size_t(rows);
  const int n = layout == 0 ? rows : K;
  float* y = output + size_t(t) * rows;
  const float* pbase = part + size_t(t) * rows;
  const auto* left = reinterpret_cast<const _Float16*>(gains + 8);
  const auto* right = layout == 0 ? left : left + rank * rows;
  if (layout == 0) {
    for (int i = tid; i < rows; i += 256) {
      float v = pbase[i];
      v += pbase[plane + i];
      v += pbase[2 * plane + i];
      v += pbase[3 * plane + i];
      y[i] = v;
    }
  }
  __shared__ float partial[8][8], coeff[8];
  for (int r = 0; r < rank; ++r) {
    float dot = 0.f;
    for (int k = tid; k < n; k += 256) {
      float x;
      if (layout == 0) {
        x = y[k];
      } else if (layout == 1) {
        x = static_cast<const float*>(input)[size_t(t) * K + k];
      } else {
        int frag = ((k >> 4) * 16 + (t >> 4)) * 32 + ((k & 8) << 1) + (t & 15);
        int idx = layout == 3 ? frag * 8 + (k & 7) : t * K + k;
        x = (float)static_cast<const _Float16*>(input)[idx];
      }
      dot = fmaf((float)right[r * n + k], x, dot);
    }
    dot = wave32_sum_xor(dot);
    if ((tid & 31) == 0) partial[r][tid >> 5] = dot;
  }
  lc::lds_barrier();
  if (tid < rank) {
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += partial[tid][i];
    coeff[tid] = gains[tid] * sum;
  }
  lc::lds_barrier();
  #pragma unroll 1
  for (int i = tid; i < rows; i += 256) {
    float value;
    if (layout == 0) {
      value = y[i];
    } else {
      value = pbase[i];
      value += pbase[plane + i];
      value += pbase[2 * plane + i];
      value += pbase[3 * plane + i];
    }
    for (int r = 0; r < rank; ++r)
      value = fmaf((float)left[r * rows + i], coeff[r], value);
    y[i] = value;
  }
}
