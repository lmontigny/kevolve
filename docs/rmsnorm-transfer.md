# Does the H100 RMSNorm improvement transfer?

**The faster kernel depends on both GPU and shape.** At 1,024 × 4,096,
the vector implementation won every pair on H100 and lost every pair on
B200. Reshaping the same number of elements into twice as many rows made
the vector implementation faster on both GPUs. At width 4,095 it took its
scalar fallback and lost on both.

## Fixed sources across shapes

We froze the [original H100 winner](feedback-search.md#vector-search)
before measuring these cases. No search or model chose a different kernel
per shape. Each entry is a median of six independent builds and timings on
one worker, in microseconds per launch. The ratio is the median of the six
paired block/vector ratios, computed before rounding. Above one favors vector.

| GPU | Rows × width | Block µs | Vector µs | Ratio | Ratio range | Vector wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | 1,024 × 4,096 | 10.374 | 9.886 | 1.044× | 1.020–1.074 | 6/6 |
| B200 | 1,024 × 4,096 | 6.944 | 8.096 | 0.857× | 0.846–0.865 | 0/6 |
| H100 | 2,048 × 2,048 | 10.666 | 9.664 | 1.103× | 1.073–1.132 | 6/6 |
| B200 | 2,048 × 2,048 | 8.414 | 7.594 | 1.107× | 1.096–1.120 | 6/6 |
| H100 | 1,024 × 4,095 | 13.957 | 14.634 | 0.957× | 0.940–0.970 | 0/6 |
| B200 | 1,024 × 4,095 | 8.013 | 12.846 | 0.625× | 0.620–0.631 | 0/6 |

The [block source](../kernels/rmsnorm/variants/block.cu) rendered with
`Tuning(8, 1, True)` has ID `3579dad74c53b3ed`. The [vector source](../kernels/rmsnorm/variants/vector.cu)
has ID `16cbe20ee5a34b63`. Both use eight warps. At aligned widths the
vector kernel retains up to 1,024 floats per row in registers. That covers
a quarter of a 4,096-wide row and half of a 2,048-wide row. The launch grid
and reduction work per row also change. The timings alone cannot tell us
which factor explains the reversal. At width 4,095 the vector source skips
packed accesses for every row. The two sources still differ in shuffle
direction and implementation.

Each shape starts with a no-op control. All six controls failed verification
without a score. The [runner](../src/kevolve/transfer.py) alternates which
kernel goes first on successive pairs. We checked source IDs, run order,
checker digests and every median against the raw samples for all 72 timings.
The two 11-sample ranges overlapped in three H100 pairs at width 4,096 and
one H100 pair at width 4,095. They were disjoint in the other 32 pairs.

## Balanced search at 1,024 × 4,096

This experiment uses the [balanced order](feedback-search.md#balanced-proposal-order)
and a shared block start. On each GPU, seeds 0–5 cover all six orders of
the three policies. Each gets four proposals from the same 32 vector
configurations. Seeded search takes the first remaining entry. Qwen2.5-Coder
1.5B running on CPU via Ollama 0.13.5 chooses an index with either timing
alone or timing and compiler resource counts. The historical vector winner
is in the seeded budget only on seed 1.

We recompile and time the winner and the starting source separately after
selection, reversing the order on odd seeds. A policy can retain the start.
This measures what each policy found at the original shape. The two
additional shapes above only test the frozen pair.

The table shows medians of six fresh measurements per policy in microseconds.
The ratio uses each trial's own fresh start and winner measurements.

| GPU | Policy | Start µs | Winner µs | Winner range µs | Median ratio | Kept start |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H100 | Seeded | 10.253 | 9.734 | 9.626–10.227 | 1.054× | 1/6 |
| H100 | Timing | 10.282 | 10.054 | 9.514–10.349 | 1.023× | 3/6 |
| H100 | Compiler | 10.272 | 9.760 | 9.517–10.304 | 1.030× | 2/6 |
| B200 | Seeded | 6.962 | 6.963 | 6.954–6.966 | 1.000× | 6/6 |
| B200 | Timing | 6.955 | 6.963 | 6.960–7.043 | 0.989× | 6/6 |
| B200 | Compiler | 6.962 | 6.963 | 6.864–6.966 | 1.000× | 6/6 |

**No clear model advantage emerged.** On H100, seeded search found four
distinct vector winners across five seeds. Each beat its freshly measured
start. On B200, all 18 trials retained the block start. Differences between
fresh B200 measurements reflect variation when running identical sources.
Together the policies covered 20 of 32 vector configurations on H100 and
19 on B200. These runs cannot establish the best configuration overall.

With and without compiler counts, Qwen chose the same source at 21 of 24
proposal positions on each GPU. We checked the shared orders, prompts,
selected indices, source IDs, 180 search timings and 72 confirmation timings
against the recorded histories. Both no-op controls failed without a score.

## Protocol and limits

On 2027-01-01 we used separate Modal allocations for search and fixed pairs.
Each study used one NVIDIA H100 80GB HBM3 (`sm_90`) and one NVIDIA B200
(`sm_100`), driver 620.70.10, `nvidia/cuda:12.8.1-devel-ubuntu22.04` and
nvcc 12.8.93. Clocks were unlocked. The paired workers reported power limits
of 700 W and 1,000 W respectively. The before/after probes are snapshots
outside timing. Repeats share a worker and do not estimate variation between
machines.

The [trusted checker](../kernels/rmsnorm/harness/README.md#hardware-timing)
uses weighted FP32 RMSNorm, epsilon 1e-5, one 256-thread block per row,
five public and four held-out tests and a CPU reference on the timed shape
before and after measurement. It reuses buffers and warms up for at least
500 ms. Each score is the median of 11 CUDA-event samples of ten launches.
These numbers exclude compilation, model inference, transfers and CPU checks.
There is no matched external library baseline.

The balanced searches used the [original checker digests](paired-search.md#reproduce).
The paired study used the same reference header and an expanded `verify.cu`
with SHA-256 `d7affb1564f5df8aa230010d66702e6153165f76cfe3cb332e915403d1011d73`.
For a byte-identical search checker, use the [original host source](https://github.com/lmontigny/kevolve/blob/966b50dea61f08cb152ef967869f7f2c2fe334fb/src/kevolve/harness/verify.cu)
in a separate checkout. The default timing case is unchanged. The trusted evaluator selects the
case and rejects mismatched receipts.

## Reproduce

From the repository root with the optional Modal CLI configured, choose
one command per experiment. Each requests one billable GPU with no automatic
retries. The fixed comparison has a 300-second worker limit. The model
comparison has a 900-second limit.

```sh
modal run --detach -m scripts.modal_transfer --gpu H100
modal run --detach -m scripts.modal_transfer --gpu B200
modal run --detach -m scripts.modal_compare --three-way --vectorized --gpu H100
modal run --detach -m scripts.modal_compare --three-way --vectorized --gpu B200
```

The runners save versioned JSON under `.kevolve/modal/` before checking for
an incomplete experiment. Use the same module with `--resume fc-...` to
retrieve a detached call without launching another GPU. Raw histories stay
local. The local report IDs identify the measurements above.

| Study | H100 | B200 |
| --- | --- | --- |
| Fixed sources | `4c24c553d0a34c8896378bd07ab95f5c` | `1bad643929604be0817010690bd72bce` |
| Balanced search | `d46379bef5604f7c9a27c394395ed9e2` | `1723bf2e40184d1b9dac2cd744401d62` |
