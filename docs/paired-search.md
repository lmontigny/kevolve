# Does a local model improve RMSNorm search?

**No advantage was demonstrated in this H100 experiment.** On 2026-12-30,
Qwen2.5-Coder and seeded search chose the same winning source in all four
pairs, although 11 of 16 proposals differed at the corresponding step.
The model selected from 32 configurations of a single parallel kernel.
This result says little about a model allowed to rewrite the CUDA algorithm.

## Results

The table gives microseconds per launch. **Best** includes the starting
kernel. **Repeat** is a fresh measurement after selection. Lower is better.

| Seed | Policy | Start | Best | Start repeat | Winner repeat | Winning source |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | Seeded | 9.904 | 9.904 | 10.186 | 10.336 | Start |
| 0 | Qwen | 10.246 | 10.246 | 10.150 | 10.214 | Start |
| 1 | Qwen | 10.214 | 10.214 | 10.074 | 10.253 | Start |
| 1 | Seeded | 10.192 | 10.192 | 9.942 | 10.298 | Start |
| 2 | Seeded | 10.378 | 10.378 | 10.237 | 9.968 | Start |
| 2 | Qwen | 10.003 | 10.003 | 10.310 | 10.406 | Start |
| 3 | Qwen | 10.170 | 9.914 | 10.189 | 10.214 | Four accumulators |
| 3 | Seeded | 10.154 | 9.955 | 10.182 | 9.987 | Four accumulators |

Across seeds the median winner repeat was **10.142 µs** for seeded search
(9.968–10.336) and **10.234 µs** for Qwen (10.214–10.406). Both policies
measured identical winning source code for each seed. The latency gap
between those repeats therefore cannot establish a policy advantage.

On seed 3, both policies found the four-accumulator XOR kernel
(`fd97b2cba14c4197`) on proposal two. On confirmation it took 1.9% less
time than the fresh baseline in one trial and 0.3% more in the other.
Even two measurements of the same starting source differed by up to 3.6%
on seeds 0–2. Four pairs on one device and one shape leave the small
differences unresolved.

Each policy completed 20 search evaluations (four starts and 16 proposals)
with zero failures, plus eight fresh confirmations. All 56 timings passed
verification. The no-op control failed as expected without receiving a score.
The model returned indices `[0,2,1,1]`, `[1,1,1,0]`, `[1,0,7,7]` and
`[0,0,0,4]` in seed order. Seeded search always chose index zero.

## What each policy could see

Both policies started from the eight-warp, one-accumulator XOR kernel
(`3579dad74c53b3ed`). It had the lowest observed H100 median in the
[earlier comparison](modal-h100-b200.md), close to the down-shuffle variant.
The serial kernel was excluded.

- **Seeded** chose the first untried configuration in the
  [generator](../src/kevolve/rmsnorm.py) order. It prioritizes fewer changes
  from the parent and breaks ties with a stable hash of seed, parent and tuning.
- **Model** saw the same ordering, the parent source and its measured median.
  Qwen2.5-Coder chose one zero-based index. It could only vary the active
  warps, accumulator count and shuffle method. It could not edit source,
  change the harness or see held-out inputs.

The [paired runner](../src/kevolve/comparison.py) used seeds 0, 1, 2 and 3.
Seeded went first for 0 and 2. Each policy measured the starting kernel,
then four distinct proposals per seed. The winner could be the starting
kernel. Each policy then recompiled and timed its winner and the starting
kernel separately, even if they had identical source. The first policy
rechecked the starting kernel first and the second reversed this order.
The repeats never influenced search or selection.

## Measurement protocol

- One Modal NVIDIA H100 80GB HBM3, FP32 inputs of 1,024 rows × 4,096 columns, 256 threads per
  block. Buffers were reused and clocks were not locked.
- The [fixed harness](../kernels/rmsnorm/harness/README.md#hardware-timing)
  checks five public cases, four held-out cases and the timed input. It
  warms up for at least 500 ms, then measures 11 CUDA-event samples of ten
  launches each. Each timing in the table is the median of those samples.
- Model inference ran on the worker CPU through Ollama on loopback.
  The endpoint reported zero bytes of model VRAM. CUDA events exclude
  model inference, compilation, transfers and validation. Equal evaluation
  budgets do not imply equal wall time or cost.
- Ollama 0.13.5, temperature zero, 8,192-token context,
  [qwen2.5-coder:1.5b](https://ollama.com/library/qwen2.5-coder:1.5b),
  manifest `d7372fd828518a4d38b1eb196c673c31a85f2ed302b3d1e406c4c2d1b64a0668`.
  Seeds control search ordering and verification. Model output may vary.

## Reproduce

The completed run used Modal CLI 1.7.1, `nvidia/cuda:12.8.1-devel-ubuntu22.04`,
nvcc 12.8.93, `sm_90` and driver 620.70.10. All evaluations used these
fixed harness SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| `rmsnorm.hpp` | `c46c724960293f48d36833fcffac24957a3454499c19fb19d8725ed7ca5099ff` |
| `verify.cu` | `1fff41b440f00f77e98ce65037465f16c34fab99950b31105e2f98d440c735b9` |

Local report ID `b98f17ea30664a7780e663881251493f`. Raw histories stay
outside the repository.

Run from the repository root with the optional Modal CLI configured.
The first command builds the image and checks the model on CPU. The second
uses one billable H100 with no automatic retries. The current worker limit
is 720 seconds to accommodate the [three-way comparison](feedback-search.md).
The original run had a 360-second limit.
The [Modal runner](../scripts/modal_compare.py) checks the Ollama archive
and model manifest digests before benchmarking. The replay flag restores
the original parent-distance order. New runs default to
[balanced proposal order](feedback-search.md#balanced-proposal-order).

```sh
modal run -m scripts.modal_compare --prepare-only
modal run --detach -m scripts.modal_compare --legacy-order
```

Save the printed function call ID. If the client disconnects, retrieve the
same call with `modal run -m scripts.modal_compare --resume fc-...`.
The runner writes `.kevolve/modal/comparison-*.json` with the environment,
source, selection indices, failures, raw samples and repeat histories.
An invalid selection consumes a proposal. A failed trial stops the comparison
and saves an incomplete report. A cancelled worker may return no history.

One earlier launch was cancelled when the local client disconnected before
receiving a report. It contributed no results. The repeat used detached mode.
