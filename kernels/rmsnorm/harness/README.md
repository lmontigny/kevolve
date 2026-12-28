# Fixed RMSNorm harness

The [host checker](../../../src/kevolve/harness/verify.cu) and
[CPU reference](../../../src/kevolve/harness/rmsnorm.hpp) ship with the Python
package. The evaluator compiles the candidate to a device-only cubin, builds
the checker separately, and loads the cubin through the CUDA Driver API.
Only the checker chooses the cases, launch, reference and tolerances.
Workload-local harness files are ignored. Run reviewed candidates in a
controlled environment. Separate compilation does not sandbox GPU code.

## Hardware smoke check

Use a Linux CUDA environment with `nvcc`, a compatible GPU driver, the
`libcuda` development link and headers exposing
[`cuFuncGetParamInfo`](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-driver-api/group__CUDA__EXEC.html).
The initial target is CUDA 12.8 on an RTX 4070 Super. From the repository root
with kevolve installed, run

```sh
kevolve optimize kernels/rmsnorm --backend cuda --iterations 0 \
  --architecture sm_89 --verify-rmsnorm
```

Expect exit code 0 and `verified` in the JSON history for a passing baseline.
For a negative control, copy `kernels/rmsnorm` to a temporary directory,
preserve the directory name `rmsnorm`, and replace the output expression in
the copy with `0.0f`. Run the command against the copy. Expect exit code 1,
`incorrect`, and the first mismatch in `feedback.harness_run.stderr`.
Compiler or driver errors warrant investigation even if the exit code is 1.
Each process has its own timeout set by `--compile-timeout`.
Both outcomes leave the benchmark unrun and the population empty.

## Fixed contract

Export the exact `extern "C"` signature in [candidate.cu](../candidate.cu).
Device 0 runs one 256-thread block per row. The checker initializes the
output to NaN and compares every float to a double-precision CPU reference.
Both values must be finite and satisfy
`abs(actual - expected) <= 1e-5 + 1e-4 * abs(expected)`.

| Rows × width | Epsilon | Coverage |
| --- | --- | --- |
| 1 × 1 | 1e-5 | Scalar and signed weight |
| 2 × 31 | 1e-5 | Zero input and incomplete warp |
| 3 × 32 | 1e-6 | Small input sensitive to epsilon |
| 5 × 257 | 1e-5 | Tail beyond one block of columns |
| 4 × 4096 | 1e-5 | Wide rows and mixed signs |
