# Why did compiled PyTorch win on B200?

**Giving nvcc a non-aliasing guarantee closed most of the gap.** At
1,024 × 4,096 on B200, the original CUDA block kernel took 6.629 µs.
Adding `__restrict__` to its three pointers reduced that to 5.853 µs.
Compiled PyTorch still led at 5.739 µs. Increasing the CUDA launch to
512 threads made it slower. The cause of the remaining 0.114 µs gap
is unresolved.

This follow-up to the [library benchmark](rmsnorm-baselines.md) compares
weighted FP32 RMSNorm on both GPUs. We measured the baseline again on
each worker. All differences below use those same-worker measurements.

## Unprofiled CUDA graph timings

Each entry is the median of six passes in microseconds per operation.
Ranges span the six pass medians. Lower is better.

| Implementation | H100 µs | H100 range | B200 µs | B200 range |
| --- | ---: | ---: | ---: | ---: |
| `block` | 9.290 | 9.258–9.539 | 6.629 | 6.579–6.762 |
| `restrict` | 8.517 | 8.448–8.554 | 5.853 | 5.837–5.942 |
| `block512` | 9.867 | 9.821–9.910 | 8.013 | 7.990–8.090 |
| `restrict512` | 8.952 | 8.909–9.018 | 6.454 | 6.451–6.550 |
| `fixed` | 9.382 | 9.338–9.456 | 8.402 | 8.397–8.486 |
| `fixed_restrict` | 8.530 | 8.490–8.582 | 8.400 | 8.400–8.496 |
| `vector_down` | 8.483 | 8.435–8.557 | 7.581 | 7.488–7.584 |
| `vector_xor` | 8.544 | 8.490–8.624 | 7.586 | 7.578–7.635 |
| `vector_full` | 9.176 | 9.021–9.290 | 6.554 | 6.461–6.582 |
| `compiled` | 11.110 | 11.034–11.120 | 5.739 | 5.734–5.747 |

## What changed

- **Pointer aliasing.** The input, weight and output buffers are disjoint.
  `restrict` tells the compiler it can rely on that fact. With 256 threads,
  it beat `block` in all six passes on both GPUs. Median latency fell 11.7%
  on B200 and 8.3% on H100. These results apply to separate allocations.
  In-place execution would need a separate contract.
- **Launch size.** Both PyTorch traces showed one fused Triton kernel,
  1,024 blocks and 512 threads per block. The CUDA controls also launched
  one kernel with one block per row. `block512` and `restrict512` use 16
  active warps instead of eight. Matching PyTorch's thread count slowed
  both CUDA variants on both GPUs. This changes per-thread work and the
  number of warp partials too.
- **Width specialization.** `fixed` passes a literal 4,096 to an inlined
  copy of the block algorithm at this width and retains a general fallback.
  `fixed_restrict` also applies the pointer guarantee. The specialized
  path cost time on B200. It gave no clear improvement on H100.
- **Input reuse and reductions.** `vector_down` and `vector_xor` retain
  one `float4` per thread and differ in shuffle direction. Their timing
  ranges overlap on both GPUs. Increasing retention to four vectors per
  thread (`vector_full`, XOR) covers the entire row. It helped on B200 and
  hurt on H100. The compiler reported 42 versus 34 registers per thread
  on B200 and 47 versus 32 on H100, with no spills.

The [trusted controls](../src/kevolve/profiling.py) derive from digest-checked
templates. Only the two named 512-thread controls use the wider launch in the
profiling worker. The standard evaluator, population and search space are unchanged.

## Compiler and profiler evidence

For the 256-thread pair the only source edit was the three pointer
qualifiers. A CPU-only compiler replay on 2027-01-02 produced these
instruction forms from the measured source IDs.

| Source | ID | PTX load | SASS load |
| --- | --- | --- | --- |
| Block | `3579dad74c53b3ed` | `ld.global.f32` | `LDG.E` |
| Restricted | `c1bdf73ee05c7a5f` | `ld.global.nc.f32` | `LDG.E.CONSTANT` |

Both targets had 39 static SASS global load instructions in each version.
The [PTX documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld-global-nc)
describes the optional read-only cache path. Both kernels used 36 bytes
of shared memory, no spills, and 31 registers per thread on B200 or 30
on H100. The change in load instructions is consistent with the timing
improvement. Static counts cannot establish how many bytes reached DRAM.

The PyTorch activity traces reported 26 registers per thread on B200 and
24 on H100, with 64 bytes of shared memory. The generated Inductor
wrappers show two input loads, with `evict_last` for the reduction and
`evict_first` for normalization, and a weight load with `evict_last`.
These are compiler hints. Cache hits, stalls and achieved occupancy
remain unmeasured.

Nsight Compute 2025.1.1 exited with code 9 and `LibraryNotLoaded` on
both GPUs. [Modal documents that GPU profiling is disabled by default](https://modal.com/docs/guide/gpu).
The worker preserved the diagnostic. PyTorch activity traces captured
19 of the 20 final calls. The B200 `vector_full` trace returned no kernel
events. Its register count above comes from ptxas. The timing data were
collected independently, before the profilers ran.

## Protocol and reproduction

On 2027-01-01 we used one Modal H100 80GB HBM3 and one B200 for the
final runs, driver 620.70.10, CUDA image 12.8.1, nvcc 12.8.93, PyTorch
2.8.0+cu128, CuPy 13.6.0 and unlocked clocks. All nine CUDA sources,
eager PyTorch and compiled PyTorch passed the [12 shared fixtures](rmsnorm-baselines.md#correctness).
Eager PyTorch was only a correctness check. All timed paths used the same
inputs, stream, epsilon 1e-5 and CUDA graph protocol. Each pass used at
least 500 ms of warm-up and 11 CUDA-event samples of ten calls. Passes
alternated forward and reverse order. We checked all 120 final medians
against the samples, source IDs, shapes, order and reference digests.

An earlier eight-way B200 pilot motivated the 512-thread controls. Its
block, restricted and compiled medians were 6.355, 5.934 and 5.758 µs.
The pilot is separate from the table. The different size of the gain
on a second worker is one reason to avoid generalizing the percentage.

From the repository root with Modal configured, the first three commands
use CPU workers. Each of the last two requests one billable GPU for at most
360 seconds with no automatic retries.

```sh
modal run -m scripts.modal_profile --prepare-only
modal run -m scripts.modal_compiler --profile-controls --gpu B200
modal run -m scripts.modal_compiler --profile-controls --gpu H100
modal run --detach -m scripts.modal_profile --gpu B200
modal run --detach -m scripts.modal_profile --gpu H100
```

Recover a detached run with `modal run -m scripts.modal_profile --resume fc-...`.
The versioned reports under `.kevolve/modal/` retain partial runs and raw
diagnostics. `complete` describes the timed comparison. Check `ncu.status`
and each `activity` entry independently before using profiling evidence.

| Local report | H100 | B200 |
| --- | --- | --- |
| Final profile | `769a8a6f94014d1a8edcf4c5fdb58e45` | `5b6bbb1b7e1c48a18e9a8c75cdc4470a` |
| Compiler replay | `a47932e3c56c41b8b0fd8d476b3664bf` | `b8c797ddb2574c828f035e9e3b6a6578` |
| Pilot | — | `bb0a30106c3e4eae9757346ccc291526` |
