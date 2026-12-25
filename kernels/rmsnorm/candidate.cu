// Initial RMSNorm candidate. The fixed correctness and benchmark harness will
// be added separately in milestone 2 and is never part of candidate mutation.
extern "C" __global__ void rmsnorm_candidate(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int width,
    float epsilon) {
  // A deliberately serial but straightforward baseline: one thread owns a row.
  // Milestone 2 will compile and verify it against the fixed harness.
  const int row = blockIdx.x;
  if (row >= rows || threadIdx.x != 0) return;

  float sum_squares = 0.0f;
  for (int column = 0; column < width; ++column) {
    const float value = input[row * width + column];
    sum_squares += value * value;
  }
  const float inverse_rms = rsqrtf(sum_squares / width + epsilon);
  for (int column = 0; column < width; ++column) {
    output[row * width + column] =
        input[row * width + column] * inverse_rms * weight[column];
  }
}
