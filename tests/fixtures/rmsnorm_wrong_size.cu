// Argument 5 takes eight bytes. The host supplies a four-byte float.
// The checker must reject this signature before passing pointers to the driver.
extern "C" __global__ void rmsnorm_candidate(
    const float*, const float*, float*, int, int, double) {}
