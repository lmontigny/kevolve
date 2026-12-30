// Fixture kernel: a dynamically indexed local array forces a stack frame,
// and a low register cap forces spills.
extern "C" __global__ void spill_candidate(const float* in, float* out, int n, int k) {
  float local[64];
  for (int i = 0; i < 64; ++i) local[i] = in[(threadIdx.x + i) % n] * (i + 1);
  float acc = 0.f;
  for (int i = 0; i < 64; ++i) acc += local[(i * k + threadIdx.x) & 63] * local[i];
  out[threadIdx.x] = acc;
}
