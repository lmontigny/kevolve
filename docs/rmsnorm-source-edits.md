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
from all 32 existing configurations. The [compiler comparison](#compiler-comparison)
shows which additions changed.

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

## Compiler comparison

On 2026-12-31 we recompiled both sources for `sm_90` on CPU-only Modal
workers. **The edit survived compilation.** Only three `add.f32` lines
changed in PTX. The original sums four values in sequence. The edited
version computes two independent pairs, then adds the results.

The native instructions confirm this. Here are the three floating-point
adds before the first warp shuffle, with addresses from `cuobjdump`.
The unrelated `UMOV` moves from offset `0990` to `0980`.

| Original | Balanced |
| --- | --- |
| `0980 FADD R0, R9, R0` | `0990 FADD R10, R11, R10` |
| `09a0 FADD R11, R0, R11` | `09a0 FADD R9, R9, R0` |
| `09b0 FADD R11, R11, R10` | `09b0 FADD R9, R10, R9` |

The original second add reads the first result in `R0`. The balanced
second add has no such dependency. Both still execute three additions.
Both compile to **28 registers per thread, 36 bytes of static shared memory
per block, one barrier resource, a zero-byte stack frame and zero spill
loads and stores**. The resource summary alone misses the shorter chain.
These observations cannot establish a latency improvement or explain the
small difference in the earlier timings.

### Replay the compiler comparison

```sh
modal run -m scripts.modal_compiler
```

The [script](../scripts/modal_compiler.py) reconstructs the pair from the
reviewed template, checks both source IDs, then uses the compile-only CUDA
evaluator. It runs in `nvidia/cuda:12.8.1-devel-ubuntu22.04` with nvcc
12.8.93, C++17 and `--gpu-architecture=sm_90`. Both cubin builds add
`--resource-usage` to the earlier command. The worker disassembles each
cubin with `cuobjdump --dump-sass` and emits PTX separately with `nvcc --ptx`.
This consumes Modal CPU credits. It runs no model, GPU kernel or benchmark.

Inspect `.kevolve/modal/compiler-*.json` for the sources, commands, diagnostics,
PTX, SASS and unified diffs. The replay sources matched the saved H100
report byte for byte. Two independent compilations produced identical PTX
and SASS text for each respective source. The raw comparison includes
register names and instruction encodings, so a textual difference alone
does not identify a change in dependencies.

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
