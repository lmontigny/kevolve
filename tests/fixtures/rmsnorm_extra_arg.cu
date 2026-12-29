// The first six arguments are valid, but the host has no seventh pointer.
// The checker must reject this signature before launch.
extern "C" __global__ void rmsnorm_candidate(
    const float*, const float*, float*, int, int, float, int) {}
