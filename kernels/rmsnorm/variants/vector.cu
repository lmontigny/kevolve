// One 256-thread block per row. Warp zero reduces one partial per active warp.
namespace {
constexpr int kWarps = 8;
constexpr int kAccumulators = 1;
constexpr bool kButterfly = false;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ float reduce_warp(float value) {
  #pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    if constexpr (kButterfly)
      value += __shfl_xor_sync(0xffffffffu, value, delta);
    else
      value += __shfl_down_sync(0xffffffffu, value, delta);
  }
  return value;
}

__device__ __forceinline__ float squares(float4 v) {
  return fmaf(v.x, v.x, v.y * v.y) + fmaf(v.z, v.z, v.w * v.w);
}

__device__ __forceinline__ float4 normalize(float4 x, float4 w, float scale) {
  return make_float4(x.x * scale * w.x, x.y * scale * w.y,
                     x.z * scale * w.z, x.w * scale * w.w);
}
}  // namespace

extern "C" __global__ void rmsnorm_candidate(
    const float* input, const float* weight, float* output,
    int rows, int width, float epsilon) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const float* x = input + row * width;
  float* y = output + row * width;
  // Only use complete, naturally aligned vectors. Odd strides need scalar accesses.
  const bool packed = width % 4 == 0 &&
      ((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(weight) |
        reinterpret_cast<size_t>(y)) & 15) == 0;
  const int packs = width / 4;
  const auto* x4 = reinterpret_cast<const float4*>(x);
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* y4 = reinterpret_cast<float4*>(y);
  float4 cached[kAccumulators];
  __shared__ float partials[kWarps];
  __shared__ float scale;

  if (warp < kWarps) {
    float sum = 0.f;
    if (packed) {
      // Keep a bounded prefix in registers. Stream any remaining vectors twice.
      #pragma unroll
      for (int i = 0; i < kAccumulators; ++i) {
        const int col = tid + i * kThreads;
        if (col < packs) {
          cached[i] = x4[col];
          sum += squares(cached[i]);
        }
      }
      for (int col = tid + kAccumulators * kThreads; col < packs; col += kThreads)
        sum += squares(x4[col]);
    } else {
      for (int col = tid; col < width; col += kThreads)
        sum = fmaf(x[col], x[col], sum);
    }
    const float partial = reduce_warp(sum);
    if (lane == 0) partials[warp] = partial;
  }
  __syncthreads();
  if (warp == 0) {
    const float total = reduce_warp(lane < kWarps ? partials[lane] : 0.f);
    if (lane == 0) scale = rsqrtf(total / width + epsilon);
  }
  __syncthreads();

  if (warp < kWarps) {
    const float s = scale;
    if (packed) {
      #pragma unroll
      for (int i = 0; i < kAccumulators; ++i) {
        const int col = tid + i * kThreads;
        if (col < packs) y4[col] = normalize(cached[i], w4[col], s);
      }
      for (int col = tid + kAccumulators * kThreads; col < packs; col += kThreads)
        y4[col] = normalize(x4[col], w4[col], s);
    } else {
      for (int col = tid; col < width; col += kThreads)
        y[col] = x[col] * s * weight[col];
    }
  }
}
