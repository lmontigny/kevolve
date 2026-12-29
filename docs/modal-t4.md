# RMSNorm on a Modal Tesla T4

On 2026-12-29 the serial baseline took **1.314406 ms** per launch and the
fastest parallel kernel took **0.173875 ms** for a 1,024 × 4,096 FP32
matrix. The ratio of medians was **7.56×**. The winner was the existing
[block kernel](../kernels/rmsnorm/variants/block.cu), candidate
`ab46a8fbf3c58b67`. None of the other 31 tunings improved its median.
The comparison is against the deliberately serial
[baseline](../kernels/rmsnorm/candidate.cu) `a76f2ccdb0754e2d`.
It says nothing about a library kernel, another shape or an RTX 4070 Super.

## Reproduce

With an authenticated Modal CLI, run from the repository root. This command
uses Modal credits. It requests one T4 for a single function invocation with
a 180-second timeout and no configured retries. No credentials go into the
repository. The runner mounts kevolve Python sources, the two host harness
files, the two RMSNorm sources and the no-op fixture.

```sh
modal run scripts/modal_rmsnorm.py --gpu T4 --iterations 32 --seed 0
```

The current runner uses CUDA 12.8.1 for all three GPU models. To repeat the
original T4 setup with CUDA 12.4.1, use the
[original runner](https://github.com/lmontigny/kevolve/blob/ba99248/scripts/modal_rmsnorm.py)
at revision `ba99248` and omit `--gpu T4`.

For a smaller correctness check, use `--iterations 1 --verify-only`. A
short timed run uses `--iterations 6`. Each invocation saves a local JSON
file in `.kevolve/modal/`. It contains the control and search histories,
compiler and device details. Inspect the search with

```sh
jq '.search.history.attempts[] |
    {id: .candidate.candidate_id, status, ms: .evaluation.score,
     samples: .evaluation.feedback.timing.samples_ms}' .kevolve/modal/FILE.json
```

## Full sweep

The [seeded generator](../src/kevolve/rmsnorm.py) used seed 0 and a population
limit of five. No LLM was used. The no-op failed at public output index 0
and received no timing score. The serial kernel and all 32 configurations
passed five public cases, four seeded held-out cases and the timing shape.
All medians below are in **milliseconds per launch**.

| Active warps | Accumulators per thread | Shuffle down | Shuffle XOR |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.298403 | 0.298765 |
| 1 | 2 | 0.348810 | 0.349962 |
| 1 | 4 | 0.334250 | 0.334467 |
| 1 | 8 | 0.334182 | 0.333376 |
| 2 | 1 | 0.229990 | 0.229926 |
| 2 | 2 | 0.242054 | 0.241850 |
| 2 | 4 | 0.236381 | 0.236378 |
| 2 | 8 | 0.235725 | 0.235702 |
| 4 | 1 | 0.196608 | 0.196627 |
| 4 | 2 | 0.199226 | 0.199018 |
| 4 | 4 | 0.197427 | 0.197565 |
| 4 | 8 | 0.197453 | 0.197328 |
| 8 | 1 | **0.173875** | 0.174285 |
| 8 | 2 | 0.178944 | 0.178874 |
| 8 | 4 | 0.177078 | 0.177110 |
| 8 | 8 | 0.177110 | 0.177146 |

Every eight-warp configuration beat every four-warp configuration in this
run. With eight warps and one accumulator, the down and XOR medians differed
by about 0.24%. Their sample ranges overlapped (0.173318–0.174198 and
0.173875–0.174506 ms). A single sweep cannot establish a reliable advantage
between those two shuffle instructions.

## Repeatability

Two shorter searches used the same protocol and seed. Both included the
serial baseline and the two leading configurations. Times are median ms
per launch for eight active warps and one accumulator in the parallel columns.

| Search run | Serial | Shuffle down | Shuffle XOR |
| --- | ---: | ---: | ---: |
| Six variants, `20261229T112816Z-0ae34654` | 1.335910 | 0.173862 | 0.174371 |
| Full sweep, `20261229T112915Z-ddde2cfd` | 1.314406 | 0.173875 | 0.174285 |
| Six variants, `20261229T131203Z-41570826` | 1.311290 | 0.174134 | 0.173670 |

XOR led in the last run and shuffle down led in the first two. Both stayed
near 0.174 ms. The change in measured ranking also changed which parent
the search selected for the sixth mutation. The seed fixes tie breaking,
while hardware timings can change the search path.

## Measurement conditions

- Run `20261229T112915Z-ddde2cfd`, Modal CLI 1.7.1, Tesla T4, 15,360 MiB,
  compute capability 7.5, driver 620.70.10. Clocks and power were not locked.
- Image `nvidia/cuda:12.4.1-devel-ubuntu22.04` with Python 3.12,
  `nvcc` 12.4.131, C++17 device-only cubins targeting `sm_75`.
- One block of 256 threads per row. Epsilon 1e-5. The
  [checker](../src/kevolve/harness/verify.cu) verifies the timing shape before
  warm-up and checks its final output again. See the
  [timing protocol](../kernels/rmsnorm/harness/README.md#hardware-timing).
- The score is the median of 11 CUDA-event intervals divided by 10 launches
  each. The input and weight buffers are reused. Transfers, compilation,
  reference computation and remote startup are outside the measurement.
- An earlier pilot with just five warm-up launches showed pronounced drift
  in the serial samples. It is excluded. With at least 500 ms of warm-up the
  serial samples ranged from 1.312957 to 1.316045 ms in the full sweep.
