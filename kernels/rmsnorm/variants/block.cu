// The fixed RMSNorm checker launches one 256-thread block per row.
namespace {
constexpr int kWarpSize = 32;
constexpr int kWarps = 256 / kWarpSize;

__device__ __forceinline__ float warp_sum(float value) {
  // All 32 lanes participate, including lanes with no input columns.
  for (int delta = kWarpSize / 2; delta > 0; delta /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, delta);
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

  float sum = 0.0f;
  for (int col = tid; col < width; col += blockDim.x) {
    const float x = input[base + col];
    sum = fmaf(x, x, sum);
  }
  sum = warp_sum(sum);
  if (lane == 0) partials[warp] = sum;
  __syncthreads();

  // The first warp reduces eight partial sums, padded with zeroes.
  if (warp == 0) {
    const float total = warp_sum(lane < kWarps ? partials[lane] : 0.0f);
    if (lane == 0) inverse_rms = rsqrtf(total / width + epsilon);
  }
  __syncthreads();

  for (int col = tid; col < width; col += blockDim.x) {
    output[base + col] = input[base + col] * inverse_rms * weight[col];
  }
}
