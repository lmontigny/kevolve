# RMSNorm on H100 and B200

On 2026-12-29, kevolve ran the same four FP32 kernels on one NVIDIA H100
80GB HBM3 and one NVIDIA B200 through Modal. The eight-warp XOR kernel
took **10.163 µs on H100 and 6.960 µs on B200**. That is 31.5% less
time per launch on B200 for this shape and measurement protocol.

## Median microseconds per launch

| Kernel | Source ID | T4¹ | H100 | B200 |
| --- | --- | ---: | ---: | ---: |
| Serial baseline | `a76f2ccdb0754e2d` | 1,314.406 | 233.798 | 228.147 |
| 8 warps, down | `ab46a8fbf3c58b67` | 173.875 | 10.266 | 6.963 |
| 4 warps, down | `851655d35fe421cc` | 196.608 | 11.677 | 9.626 |
| 8 warps, XOR | `3579dad74c53b3ed` | 174.285 | 10.163 | 6.960 |

¹ The [T4 sweep](modal-t4.md) used CUDA 12.4.1. Both new runs used CUDA
12.8.1. The four source files and both harness digests matched across all
three runs. The parallel kernels used one FP32 accumulator per thread.

The two eight-warp variants had overlapping sample ranges on each newer GPU.
On B200 their medians differed by only 0.003 µs. Treat the shuffle choice as
unresolved. These runs covered three of the 32 available configurations on
each newer GPU. They do not determine the fastest configuration overall.

## Protocol and limits

- 1,024 rows × 4,096 columns, one 256-thread block per row. Each GPU rejected
  the no-op without a score. All four kernels passed five public and four
  held-out cases plus checks on the timed input before and after timing.
- The [fixed harness](../kernels/rmsnorm/harness/README.md#hardware-timing)
  warmed up for at least 500 ms and measured 11 samples of ten launches.
  The table converts the recorded median from milliseconds to microseconds.
  Allocation, host transfers and correctness checks are outside the events.
- The same input and weight buffers are reused. Cache effects and launch
  overhead can influence these short timings. Clocks and power were not
  locked. The results describe this workload, not general GPU throughput.
- Modal CLI 1.7.1, `nvidia/cuda:12.8.1-devel-ubuntu22.04`, nvcc 12.8.93
  and NVIDIA driver 620.70.10 on both newer GPUs. H100 used `sm_90`
  (run `20261229T133316Z-ba1b6cd5`). B200 used `sm_100`
  (run `20261229T132521Z-d051764f`).

## Reproduce

Each command consumes Modal credits. The [runner](../scripts/modal_rmsnorm.py)
checks the exact device model and compute capability, uses a single GPU and
sets a 180-second function timeout with no retries.

```sh
modal run scripts/modal_rmsnorm.py --gpu H100 --iterations 3 --seed 0
modal run scripts/modal_rmsnorm.py --gpu B200 --iterations 3 --seed 0
```

Look under `.kevolve/modal/` for the control, search history and raw samples.
Compare source IDs when rerunning, since timing affects parent selection.
