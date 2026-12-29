// The fixed RMSNorm checker launches one 256-thread block per row.
namespace {
constexpr int kWarpSize = 32;
// Only these three constants vary during RMSNorm search.
constexpr int kWarps = 8;
constexpr int kAccumulators = 1;
constexpr bool kButterfly = false;
constexpr int kThreads = kWarps * kWarpSize;

__device__ __forceinline__ float warp_sum(float value) {
  // All 32 lanes participate, including lanes with no input columns.
  for (int delta = kWarpSize / 2; delta > 0; delta /= 2) {
    if constexpr (kButterfly) {
      value += __shfl_xor_sync(0xffffffffu, value, delta);
    } else {
      value += __shfl_down_sync(0xffffffffu, value, delta);
    }
  }
  return value;  // Lane zero holds the sum.
}
}  // namespace

extern "C" __global__ void rmsnorm_candidate(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int width,
    float epsilon) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
  const int base = row * width;
  __shared__ float partials[kWarps];
  __shared__ float inverse_rms;

  // Keep both barriers unconditional even when using fewer than eight warps.
  if (warp < kWarps) {
    float sums[kAccumulators] = {};
    for (int start = tid; start < width; start += kThreads * kAccumulators) {
      #pragma unroll
      for (int i = 0; i < kAccumulators; ++i) {
        const int col = start + i * kThreads;
        if (col < width) {
          const float x = input[base + col];
          sums[i] = fmaf(x, x, sums[i]);
        }
      }
    }
    float sum = sums[0];
    #pragma unroll
    for (int i = 1; i < kAccumulators; ++i) sum += sums[i];
    sum = warp_sum(sum);
    if (lane == 0) partials[warp] = sum;
  }
  __syncthreads();

  // The first warp reduces the active warps' partial sums, padded with zeroes.
  if (warp == 0) {
    const float total = warp_sum(lane < kWarps ? partials[lane] : 0.0f);
    if (lane == 0) inverse_rms = rsqrtf(total / width + epsilon);
  }
  __syncthreads();

  if (warp < kWarps) {
    for (int col = tid; col < width; col += kThreads) {
      output[base + col] = input[base + col] * inverse_rms * weight[col];
    }
  }
}
