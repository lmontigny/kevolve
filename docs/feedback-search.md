# Does compiler feedback help RMSNorm search?

**The vector kernel cut latency by about 6% on H100.** In six fresh
comparisons, the same vector configuration beat the tuned block baseline
every time. Seeded search tried that configuration first on every seed.
Qwen also found it, but neither search space showed a clear advantage from
giving Qwen compiler resource usage.

## Vector search

The fastest policy by median repeat time was seeded search. Its winner
was always [the default vector kernel](../kernels/rmsnorm/variants/vector.cu)
(`16cbe20ee5a34b63`). It uses eight active warps, one cached `float4` per
thread and down shuffles. The block baseline uses XOR shuffles. The new
kernel retained 1,024 of the 4,096 input floats per row for reuse and
reread the remaining vectors. The compiler reported 32 registers per
thread versus 30 for the baseline, 36 bytes of shared memory per block
for both and no spills. Several things changed together, so this experiment
cannot isolate the cause of the improvement.

All times are microseconds per launch. Start and winner are medians of
six fresh measurements after selection. The ratio is the median of the
six within-trial start/winner ratios, calculated before rounding. A value
above one favors the selected winner.

| Policy | Start | Winner | Winner range | Median ratio | Kept start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeded | 10.293 | 9.685 | 9.562–9.824 | 1.064× | 0/6 |
| Timing | 10.256 | 10.027 | 9.680–10.349 | 1.017× | 1/6 |
| Compiler | 10.306 | 10.005 | 9.645–10.470 | 1.028× | 2/6 |

Fresh confirmation medians for the seeded winner and its baseline follow.
The 11-sample ranges were disjoint in all six pairs on this worker.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block | 10.272 | 10.307 | 10.189 | 10.278 | 10.384 | 10.410 |
| Vector | 9.562 | 9.642 | 9.619 | 9.808 | 9.728 | 9.824 |

The common starting kernel is outside the vector space, so the seeded
ordering starts at the vector default. This gives it a favorable first
choice. The timing and compiler policies picked identical proposals at
20 of 24 positions and the same winner on five of six seeds. Both picked
the default as their winner on seed 0. The policies tested 21 distinct
vector configurations in total. The local report ID is
`c501ba86b7cf4ee1bcb51d0b3aff6733`.

## Original block search

On 2026-12-31, **adding compiler feedback showed no clear advantage** on
the original search space. Qwen picked the same source at the corresponding
step in 21 of 24 proposals with and without the resource summary. It selected
the same winner on four of six seeds. The compiler arm saw seven distinct
resource summaries across its 24 prompts.

| Policy | Start | Winner | Winner range | Median ratio | Kept start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeded | 10.232 | 10.197 | 10.058–10.266 | 1.009× | 4/6 |
| Timing | 10.242 | 10.248 | 10.026–10.374 | 1.000× | 3/6 |
| Compiler | 10.194 | 10.254 | 10.102–10.346 | 0.994× | 3/6 |

Across the 18 trials, ten kept the starting kernel. Even when the start
and winner were the same source, their fresh timings differed by up to
1.9%. Each policy had just one seed where a different winner beat the
fresh start. The small differences in aggregate latency are inconclusive.
The three searches covered 22 distinct proposals in total. The local
report ID is `b68e307dc1f64a53b7ad1db44a0814aa`.

## Experimental design

Each run passed its negative control, all 90 search evaluations and all
36 independent recompilations and measurements. We checked the recorded
prompts against their parents, all choice indices against the proposed
sources and every score against the raw sample median. Both reports used
the [same fixed harness digests](paired-search.md#reproduce).

Both experiments ran on 2026-12-31. Each used a Modal H100 80GB HBM3,
driver 620.70.10, `nvidia/cuda:12.8.1-devel-ubuntu22.04`, nvcc 12.8.93,
`sm_90`, Ollama 0.13.5 and Qwen2.5-Coder 1.5B. Clocks were unlocked.
The two experiments used separate allocations. The evidence covers one
timed shape, one precision and one worker per search space.

The [earlier paired experiment](paired-search.md) asked whether a local
model could beat a seeded policy. Here the question is what changes when
the same model sees compiler information. Each experiment compares three
policies on one H100 using the [same runner](../src/kevolve/comparison.py).

| Policy | How it chooses the next proposal |
| --- | --- |
| Seeded | Take the first untried configuration. Prefer fewer changes from the parent, breaking ties by a stable hash. |
| Timing | Qwen chooses an index after seeing the parent CUDA source, remaining choices, verification status, device, shape and median latency. |
| Compiler | Qwen receives the same fields plus the parent's register count, static shared memory, stack frame, spill loads and stores, and barrier count. |

The model receives no held-out inputs, seeds or harness code. It selects a
configuration of a reviewed CUDA template. It cannot change memory accesses
outside that template. The compact compiler summary contains no raw PTX or
SASS. It can miss [changes in dependencies](rmsnorm-source-edits.md#compiler-comparison).

The six seeds cover all six policy orders once. Each trial starts from
`3579dad74c53b3ed`, the eight-warp, one-accumulator XOR kernel from the
[H100 baseline study](modal-h100-b200.md). The search evaluates the start
and four distinct proposals. The winner can be the start. Fresh recompilations
and measurements of the start and winner follow selection, with winner first
on odd seeds. These repeats never influence which kernel wins.

Each policy receives the same number of evaluations. Model inference consumes
additional wall time. A proposal failure consumes its slot and prevents the
comparison from being reported as complete. The no-op control must fail
verification without a score before the first search.

## CUDA search spaces

- [Block](../kernels/rmsnorm/variants/block.cu) uses scalar accesses.
  Its 32 configurations vary active warps (1, 2, 4 or 8), FP32 accumulators
  per thread (1, 2, 4 or 8), and down or XOR shuffles. The start is one
  of these configurations and is excluded from proposals.
- [Vector](../kernels/rmsnorm/variants/vector.cu) has 32 configurations.
  The accumulator setting controls how many input `float4` values a thread
  retains for reuse. One active warp caches up to 128 floats per slot.
  Vectors beyond the cached prefix are read again for the output. If a
  row width is not divisible by four or a buffer is misaligned, the whole
  row takes the scalar path. Both paths use the fixed 256-thread launch.
  Every thread reaches both block barriers.

The vector comparison uses a different template and prompt description.
Compare the three policies within each experiment. A gain over the common
starting kernel can come from the template itself, even when seeded search
finds the same implementation.

## Balanced proposal order

The measurements above used the original parent-distance ordering.
New comparisons shuffle the eligible configurations once per seed. The
seeded policy takes the first remaining entry. Both model policies see the
same list and can select any index. Each policy removes only its own tried
entries. Changing parents leaves the relative order of the rest intact.
The common starting kernel, four-proposal budget and policy rotation stay
the same.

The [ordering function](../src/kevolve/comparison.py) uses a deterministic
hash of the tuning constants and seed cycle to assign first positions
without replacement. A full cycle spans 31 seeds for block and 32 for
vector because the common start belongs only to the block space. The
remaining positions use a separate ordering keyed by the individual seed.
Only the first position is balanced across a full cycle.

Inspect the initial positions offline from the repository root.

```sh
PYTHONPATH=src python3 - <<'PY'
from kevolve.comparison import balanced_order
from kevolve.rmsnorm import DEFAULT

for seed in range(6):
    order = balanced_order(seed, vectorized=True)
    print(seed, order[0].label(), "vector default rank", order.index(DEFAULT) + 1)
PY
```

In seeds 0–5, the vector default ranks 27, 1, 9, 15, 24 and 11. These
are list positions before selection. See the [H100 and B200 results](rmsnorm-transfer.md)
for the measured effects of running the balanced search.
Version 3 comparison reports record the complete eligible source IDs in
`candidate_order` for each seed. The separate `order` field records the
execution order of the policies. Use the saved prompts and selected indices
to reconstruct each model's choices.

## Reproduce

After configuring Modal, run the preflight on CPU. Each of the next two
commands allocates one billable H100, with a 900-second worker timeout and
no automatic retries. Ollama runs on the worker CPU at temperature zero.
The [runner](../scripts/modal_compare.py) checks the pinned model digest
and that the model uses zero GPU memory. These commands retain the original
order for the published measurements. Omit `--legacy-order` to run a new
comparison with balanced first positions.

```sh
modal run -m scripts.modal_compare --prepare-only
modal run --detach -m scripts.modal_compare --three-way --legacy-order
modal run --detach -m scripts.modal_compare --three-way --vectorized --legacy-order
```

To time just the seeded winner on an H100 with CUDA installed, run

```sh
kevolve optimize kernels/rmsnorm --variant vector --iterations 0 \
  --backend cuda --architecture sm_90 --benchmark-rmsnorm
```

Recover a detached call with `modal run -m scripts.modal_compare --resume fc-...`.
The local `.kevolve/modal/comparison-*.json` files include raw timings,
source IDs, full histories and confirmation runs. For each model trial,
inspect `comparison.groups[].trials[policy].history.prompts` and
`selected_indices` to see the inputs and responses. A repeat can produce
different choices or timings.

The [fixed harness](../kernels/rmsnorm/harness/README.md#hardware-timing)
uses five public and four held-out cases, checks the timed case before and
after measurement, and times FP32 inputs of 1,024 × 4,096 on reused buffers.
Each latency is the median of 11 CUDA-event samples of ten launches following
warm-up. Timings exclude compilation, model inference and correctness checks.
