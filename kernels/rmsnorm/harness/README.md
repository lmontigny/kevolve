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

### Held-out cases

After the public cases pass, the checker runs four held-out cases that this
table does not list. Their rows (1 to 6), widths (one each in 2–63, 65–511,
513–2047 and 2049–4096), epsilon, input scale and input data all come from a
64-bit seed through a fixed generator in
[rmsnorm.hpp](../../../src/kevolve/harness/rmsnorm.hpp). Tolerances are the
same. The evaluator passes `./verify <seed>`, where the seed is a SHA-256 of
the run's `--seed` and the candidate source, and records it as
`feedback.held_out_seed`, so a failure can be reproduced. Without an argument
the checker uses a fixed default seed. Held-out failures print `held-out`
before the shape.

They stop a candidate from passing by special-casing the five public shapes
or their closed-form inputs. They are not secret from anyone who reads the
harness source.

## Hardware timing

`--benchmark-rmsnorm` enables verification and a fixed FP32 timing case.
It runs only after the five public and four held-out cases pass. The checker
uses 1,024 rows of width 4,096 with epsilon 1e-5 and reproducible random data.
The [transfer experiment](../../../docs/rmsnorm-transfer.md) also uses two
fixed cases, 2,048 × 2,048 and 1,024 × 4,095. Only the trusted evaluator
selects a case. Candidate code has no access to the checker command.
The checker verifies the selected case against the same CPU reference before
warm-up and checks the final timed output again. The evaluator rejects
a timing report for any other shape.

Warm-up uses batches of ten launches until CUDA events report at least
500 ms. A cap of 100,000 warm-up launches prevents an infinite loop. A run
that misses the minimum is rejected. Each of 11 samples measures ten
launches on the default stream using CUDA driver events. The checker
resets the output to NaN before each sample. Allocation, data transfers,
reset and CPU comparisons are outside the timed interval.

The score is the median of the 11 per-launch means in milliseconds. Lower
is better. Inspect `attempts[].evaluation.feedback.timing` for all samples,
the actual warm-up count and duration, the device and CUDA versions.
An incorrect result, driver failure, malformed report or architecture
mismatch receives no score. Use a physical GPU and the native architecture.
The checker refuses benchmark mode when the project's simulator profile
variable `VGPU_GPU` is set.
