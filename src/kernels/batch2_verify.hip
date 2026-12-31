// The split planes are global. Only after reduction switch the Q base and
// use a local row for the physical KV address and logical RoPE depth.
extern "C" __global__ void batch2_qk_write_slide(
    const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
    _Float16* __restrict__ k0, _Float16* __restrict__ v0, _Float16* __restrict__ k1, _Float16* __restrict__ v1,
    const float* __restrict__ invf, const int* __restrict__ positions, int wphys, float scale) {
  int row = blockIdx.x / 34, head = blockIdx.x % 34, lane = row >> 4;
  float val, v;
  r6::verify_qkvg<32>(part, gate, row, head, threadIdx.x, val, v);
  // Linear descriptors are normalized to identity depth on upload.
  r3::write_slide<true>(q + lane*16*Q_DIM, val, v, lane ? k1 : k0, lane ? v1 : v0,
                        invf, positions + lane*(256/sizeof(int)), wphys, scale, row & 15, head);
}

extern "C" __global__ void batch2_qk_write_q8(
    const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate, int8_t* __restrict__ k, int8_t* __restrict__ vpool,
    _Float16* __restrict__ ks, _Float16* __restrict__ vs, const int* __restrict__ table0, const int* __restrict__ table1,
    const int* __restrict__ positions, float scale) {
  int row = blockIdx.x / 34, head = blockIdx.x % 34, lane = row >> 4;
  float val, v;
  r6::verify_qkvg<32>(part, gate, row, head, threadIdx.x, val, v);
  write_full_q8(q + lane*16*Q_DIM, val, v, k, vpool, ks, vs, lane ? table1 : table0,
                positions + lane*(256/sizeof(int)), scale, row & 15, head);
}
