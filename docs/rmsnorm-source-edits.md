# A model-written RMSNorm reduction on H100

On 2026-12-30 Qwen2.5-Coder 1.5B produced one distinct CUDA edit in three
attempts. It passed verification on a physical H100. **The edit showed no
speedup.** The next two proposals repeated the same reduction tree and were
recorded as mutation errors before compilation.

## What changed

The starting kernel from [seed 3 of the paired comparison](paired-search.md)
uses eight warps, four FP32 accumulators per thread and XOR shuffles.
The model replaced the per-thread fold just before the warp reduction.

```diff
-    float sum = sums[0];
-    #pragma unroll
-    for (int i = 1; i < kAccumulators; ++i) sum += sums[i];
+    float sum = ((sums[0] + sums[1]) + (sums[2] + sums[3]));
```

The two pairs can be added independently. Regrouping changes floating-point
rounding, so correctness must be checked again. The resulting source differs
from all 32 existing configurations. We have not established which machine
instructions changed.

## Measurements

Times are microseconds per launch. Each cell shows the median and the range
of 11 CUDA-event samples. The second pass recompiled both kernels and reversed
the order. Ranges overlap on both passes.

| Source ID | First pass | Second pass |
| --- | ---: | ---: |
| Original `fd97b2cba14c4197` | 10.262 (10.189–10.429) | 9.978 (9.754–10.067) |
| Balanced `66fa4af6a74bc562` | 10.323 (10.109–10.794) | 10.064 (9.770–11.030) |

The edited median was 0.6% higher on the first pass and 0.9% higher on
the second. This small experiment establishes that the edit works on this
workload. It cannot resolve sub-percent performance differences.

- One NVIDIA H100 80GB HBM3 on Modal, driver 620.70.10, CUDA 12.8.1,
  nvcc 12.8.93, target `sm_90`, seed 0. Report ID
  `6c957bc47e424a708ed0a071d1c27637`. Clocks were not locked.
- The no-op failed without a score. Both kernels passed all five public
  and four held-out cases, plus checks before and after timing on
  1,024 × 4,096 FP32. We used the [unchanged checker](../kernels/rmsnorm/harness/README.md)
  and the [same harness digests and model](paired-search.md#reproduce).
  Warm-up took at least 500 ms. Each sample timed ten launches on reused
  buffers. Model inference and compilation are outside CUDA events.
- Ollama 0.13.5 ran on the worker CPU at temperature zero. The first
  CPU-only preview rejected two unchanged trees and one malformed statement.
  Constraining the response format produced one valid edit and two duplicates
  in a second preview. Neither preview contributed GPU timings.

## Limits of the edit

The model gets the parent, allowed region and filtered feedback. The
[Ollama adapter](../src/kevolve/ollama.py) asks for two pairs of array
elements. With four operands there are only three distinct balanced
pairings after accounting for swaps. This measures a narrow source edit.
It cannot discover a new whole-kernel algorithm.

The [generator](../src/kevolve/rmsnorm_edit.py) accepts just a declaration
of `float sum` with additions, parentheses and each of `sums[0..3]` used
once. It parses the tree, detects duplicate groupings and reconstructs
the statement from trusted tokens. Raw model text never reaches nvcc.
The kernel signature, memory accesses, barriers, launch and host code
remain fixed. The evaluator compiles only device code to a cubin and
builds the packaged checker separately. Separate compilation alone
does not isolate arbitrary code. Use reviewed templates.

## Reproduce

From the repository root with Modal configured, the first command calls
a live model on CPU with synthetic scores. The second uses one billable
H100. Both use a single-use worker with network egress blocked, restricted
Modal access, a 180-second timeout and no retries. The image build downloads
the pinned model and dependencies before the worker starts.

```sh
modal run --detach -m scripts.modal_edit --mock
modal run --detach -m scripts.modal_edit
```

Use `modal run -m scripts.modal_edit --resume fc-...` with the printed
call ID after a disconnect. Inspect `.kevolve/modal/edits-*.json` for the
source, rejected attempts, raw samples and repeat histories. A completed
hardware report requires the negative control, a passing edit and passing
repeat runs. Rejected proposals still consume attempts.
