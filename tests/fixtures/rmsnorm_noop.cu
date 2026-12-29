// Negative control. Every output remains at the checker's NaN sentinel.
extern "C" __global__ void rmsnorm_candidate(
    const float*, const float*, float*, int, int, float) {}
