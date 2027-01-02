# Weighted FP32 RMSNorm against PyTorch and conventional tuning

**The CUDA grid winner beat compiled PyTorch on all three H100 shapes
and on B200 at width 4,095.** At 1,024 × 4,096 on B200, compiled PyTorch
was faster. At 2,048 × 2,048 on B200 the repeat ranges overlap and the
medians differ by less than 0.2%. Treat that case as a tie.

The [profiling follow-up](rmsnorm-profile.md) investigates the 4,096-wide
B200 result with controlled CUDA changes and compiler evidence.

## Median microseconds per operation

These are CUDA graph replay times on 2027-01-01. Lower is better. The
last column divides compiled PyTorch latency by the selected CUDA latency.
Above one favors CUDA. A full grid sweep chose the source, independently
of model suggestions.

| GPU | Rows × width | Block | Default vector | Grid winner | Eager | Compiled | Compiled / grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | 1,024 × 4,096 | 9.816 | 8.605 | 8.480 | 46.888 | 11.282 | 1.330× |
| B200 | 1,024 × 4,096 | 6.357 | 7.789 | 6.357 | 37.186 | 5.786 | 0.910× |
| H100 | 2,048 × 2,048 | 9.739 | 8.546 | 8.546 | 43.197 | 11.666 | 1.365× |
| B200 | 2,048 × 2,048 | 8.024 | 7.253 | 6.600 | 32.893 | 6.590 | 0.999× |
| H100 | 1,024 × 4,095 | 12.816 | 13.573 | 12.816 | 46.954 | 13.486 | 1.052× |
| B200 | 1,024 × 4,095 | 7.603 | 12.632 | 7.603 | 39.438 | 10.995 | 1.446× |

The grid kept the starting block kernel (`3579dad74c53b3ed`) in three cases.
All vector winners used eight warps. On H100, the 4,096-wide winner used
one cached vector per thread and XOR shuffles. The 2,048-wide winners used
down shuffles with one cached vector per thread on H100 and two on B200.
At width 4,095 the vector template uses its scalar fallback.

The ranges below span the four fresh measurement medians, in microseconds.

| GPU | Rows × width | Selected source ID | Grid range | Compiled range |
| --- | ---: | --- | ---: | ---: |
| H100 | 1,024 × 4,096 | `4734ae53d8d8266a` | 8.445–8.550 | 11.213–11.302 |
| B200 | 1,024 × 4,096 | `3579dad74c53b3ed` | 6.342–6.374 | 5.750–5.798 |
| H100 | 2,048 × 2,048 | `16cbe20ee5a34b63` | 8.512–8.707 | 11.645–11.680 |
| B200 | 2,048 × 2,048 | `4a3e3bbb6aff7f7c` | 6.573–6.614 | 6.579–6.602 |
| H100 | 1,024 × 4,095 | `3579dad74c53b3ed` | 12.714–12.931 | 13.456–13.549 |
| B200 | 1,024 × 4,095 | `3579dad74c53b3ed` | 7.539–7.645 | 10.947–11.027 |

These observations cover one worker of each type and one pinned PyTorch
release. They establish no advantage over specialized libraries, other
precisions or different deployment conditions.

## What the library comparison measures

The [optional runner](../scripts/modal_baselines.py) captures ten consecutive
calls per [CUDA graph](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs).
All paths use the same inputs, weights, precision, stream and CUDA-event
boundaries. Each call computes weighted RMSNorm across the last dimension
with epsilon 1e-5. The graph reuses allocations. PyTorch manages its own
outputs and intermediates. Each CUDA implementation writes a fixed output.

- **Eager** captures the GPU work of ten ordinary PyTorch
  `torch.nn.functional.rms_norm` calls.
- **Compiled** captures ten calls after
  [torch.compile](https://docs.pytorch.org/docs/2.8/generated/torch.compile.html)
  with the default Inductor backend, `fullgraph=True` and `dynamic=False`.
  Compilation takes place separately for each shape.
- **CUDA grid** uses the [block start](rmsnorm-transfer.md) and 32
  [vector settings](feedback-search.md#cuda-search-spaces). The worker
  checks both template digests, compiles device-only cubins with nvcc and
  loads them via CuPy. No caller-supplied source enters the process.

A sample is the CUDA-event time for one replay divided by ten. Each
measurement uses the median of 11 samples after at least 500 ms of warm-up.
Only CUDA implementations enter the screening sweep. We remeasure the
selected sources, block start, default vector and both PyTorch references
in four passes, alternating forward and reverse order. Each final time is
the median of those four fresh measurements using the existing graphs.

These timings exclude compilation, capture, CPU dispatch and host transfers.
They cannot be pooled with [direct-launch measurements](rmsnorm-transfer.md).
Times cover the whole captured operation, which can include several kernels.
They say nothing about end-to-end inference latency.

## Correctness

The [fixture exporter](../scripts/rmsnorm_fixtures.cpp) uses the existing
[CPU reference](../src/kevolve/harness/rmsnorm.hpp) for five public cases,
four additional cases using the default held-out seed, and all three timed
inputs. The timing data seed is the same as in the direct-launch checker.
All implementations share the same four additional cases here.

The worker first verifies rejection of an unwritten NaN output. Each of the
35 implementations must return FP32 with the expected shape and satisfy
`abs(actual - expected) <= 1e-5 + 1e-4 * abs(expected)` against the double
reference. We check the captured output before timing, reset it to NaN
before each sample and check again after timing. An error stops the study
and the runner saves the failed stage and partial results.

## Four-proposal comparisons

We pick the candidate sets before screening. Each policy has six trials
with four distinct vector proposals per trial and may keep the block start.
The same measured table supplies all trial scores. Only the screening
scores choose a winner. Each table entry below is the median across six
selected sources' fresh repeat times, counting duplicates. This replay
compares selection quality under a fixed budget. It does not measure tuning
cost or provide six independent timings of the same selected source.

- Seeded takes the first four entries in the [balanced order](feedback-search.md#balanced-proposal-order).
- [Kernel Tuner](https://github.com/KernelTuner/kernel_tuner) supplies
  `Searchspace.get_random_sample(4)` without replacement over indices into
  the same 32 configurations. Seeds 0–5 control the NumPy sampler.
  Kevolve owns evaluation. This tests one conventional sampling strategy.
- The optional Qwen columns replay the original timing-only and compiler-guided
  proposal IDs from the [balanced searches](rmsnorm-transfer.md) on the same
  GPU model. Only 1,024 × 4,096 has historical choices. Qwen receives no
  new feedback. Winners are selected again using the new graph measurements.

Times are in microseconds per operation. Dashes indicate no historical trial.

| GPU | Rows × width | Grid | Seeded | Kernel Tuner | Qwen timing | Qwen compiler |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | 1,024 × 4,096 | 8.480 | 8.778 | 9.077 | 8.939 | 8.939 |
| B200 | 1,024 × 4,096 | 6.357 | 6.357 | 6.357 | 6.357 | 6.357 |
| H100 | 2,048 × 2,048 | 8.546 | 8.736 | 8.770 | — | — |
| B200 | 2,048 × 2,048 | 6.600 | 6.800 | 6.692 | — | — |
| H100 | 1,024 × 4,095 | 12.816 | 12.816 | 12.816 | — | — |
| B200 | 1,024 × 4,095 | 7.603 | 7.603 | 7.603 | — | — |

On H100 at the original shape, seeded selection had the lowest median
of the four-proposal policies. On B200 at 2,048 × 2,048, Kernel Tuner
sampling had a lower median than seeded selection. Neither Qwen replay
beat seeded selection on the shape where we could compare them. This
experiment cannot tell us how a model would respond to live graph timings.

## Hardware and audit

Both workers used driver 620.70.10, `nvidia/cuda:12.8.1-devel-ubuntu22.04`,
nvcc 12.8.93, PyTorch 2.8.0+cu128, CuPy 13.6.0, Kernel Tuner 1.6.1 and
NumPy 2.2.6. Clocks were unlocked. Power limits are from nvidia-smi.
All 35 paths passed all 12 fixtures on each device. Both NaN controls
were rejected. We checked the recorded proposals, source IDs, 198 screen
measurements and 168 fresh measurements against the raw reports.

| Worker | Limit | Local report ID | Measurements |
| --- | ---: | --- | ---: |
| H100 80GB HBM3 (`sm_90`) | 700 W | `11ceb90bfde44c4687e8d0fa6f608feb` | 195 |
| B200 (`sm_100`) | 1,000 W | `8798b8c511ed46d3bb53d79ab0b4a4d7` | 171 |

## Reproduce

From the repository root with Modal configured, check the CPU image first.
Each subsequent command requests one billable GPU with a 600-second worker
limit, no network access during evaluation and no automatic retries.

```sh
modal run -m scripts.modal_baselines --prepare-only
modal run --detach -m scripts.modal_baselines --gpu H100
modal run --detach -m scripts.modal_baselines --gpu B200
```

These commands run the grid, both PyTorch paths and both conventional
selectors. To include Qwen replay, add `--comparison PATH` for the
corresponding local version 3 balanced vector report. To generate a fresh
report, follow the [balanced search commands](rmsnorm-transfer.md#reproduce).
New model decisions may differ. Only IDs are sent to the worker.

Use `--resume fc-...` with the same module to retrieve a detached call.
The local `.kevolve/modal/baselines-*.json` files contain versioned reports,
package versions, compiler logs, GPU probes, proposals, source IDs, event
samples, repeat order and winners. The optional libraries live only in the
worker image.
