# Attention kernel landscape for kevolve

Last reviewed: 2026-12-29.

This note separates model topology, execution algorithm, and KV-cache layout.
Those dimensions are often described as alternatives even though many can be
combined. No performance claims below are measurements from kevolve.

## What should be evolved on an RTX 4070 Super

The target is an Ada GPU (`sm_89`). The most useful first attention work is:

1. An exact, dense FP16/BF16 forward kernel using online softmax and tiled Q/K/V.
2. The same execution strategy across MHA, GQA, and MQA by varying the ratio of
   query heads to KV heads.
3. Separate prefill and autoregressive-decode workloads. Prefill is usually more
   compute-heavy; decode repeatedly streams a growing KV cache and needs a
   different work partition.
4. Causal and non-causal modes, head dimensions 64 and 128, sequence-length
   boundaries, and both contiguous and eventually paged KV layouts.

FlashAttention-2 is the appropriate strong reference for Ada: its official CUDA
implementation supports Ampere, Ada, and Hopper, FP16/BF16, and head dimensions
up to 256. FlashAttention-3 primarily exploits Hopper features such as TMA and
asynchronous warp specialization. FlashAttention-4 advances the design for
Hopper/Blackwell and is not an Ada implementation target.

## Independent design dimensions

| Dimension | Choices | Meaning for kevolve |
| --- | --- | --- |
| KV-head topology | MHA, GQA, MQA | MHA has one KV head per query head; GQA shares each KV head across a group; MQA shares one KV head across all query heads. |
| Dense execution | materialized attention, memory-efficient attention, FlashAttention-style online softmax | These preserve exact dense-attention semantics within numerical tolerance but differ in IO and tiling. |
| Phase | prefill, decode | Must be benchmarked independently; their shapes and bottlenecks differ. |
| KV storage | contiguous, paged, quantized | Storage and scheduling choice, especially important for serving and decode. |
| Mask | full, causal, sliding-window, block-sparse | Fixed masks can preserve a defined workload; learned/dynamic sparsity changes model semantics. |
| Sequence layout | fixed, variable-length/ragged | Changes indexing and load balancing, not the attention definition. |

GQA and MQA are therefore not competitors to FlashAttention. A kernel can be a
FlashAttention-style GQA or MQA kernel. The initial CUDA candidate expresses all
three topologies with `num_query_heads` and `num_kv_heads`.

## Other important approaches

- **PagedAttention** manages fragmented, dynamically growing KV caches and
  enables cache sharing. It belongs in a decode/serving workload after a
  contiguous-cache baseline.
- **FlashInfer-style kernels** specialize prefill, decode, paged KV, GQA, and
  load-balanced batching. They are valuable serving references, but their
  scheduling surface is larger than a first single-kernel workload.
- **Multi-head Latent Attention (MLA)** compresses KV state into a latent
  representation. It changes projections and cache representation, so it needs
  a separate interface and reference rather than being compared as a drop-in
  implementation of the same Q/K/V operation.
- **Native Sparse Attention and other learned sparse methods** change which
  tokens are attended and can change model quality. They should not enter a
  pure kernel speed contest unless the sparse pattern and correctness contract
  are fixed in advance.
- **Sliding-window/block-sparse attention** is suitable later because its mask
  semantics can be fixed and verified exactly.

## Proposed benchmark matrix

This example matrix covers a subset of shapes for the
[attention workload](../PLAN.md#from-rmsnorm-to-autonomous-search).

- Prefill: batch 1 and 4; sequence 128, 512, 2048, 4096; heads `(32, 32)`,
  `(32, 8)`, `(32, 1)`; head dimension 64 and 128; causal and non-causal.
- Decode: batch 1, 8, and 32; one query token; KV lengths 128, 1024, 4096,
  8192; the same head ratios and dimensions; causal contiguous KV cache.
- Dtypes: FP16 first, then BF16 if the reference and tolerance policy are sound.

The harness must report each shape separately. An aggregate objective may only
be added with documented weights; otherwise evolution can hide regressions on
important shapes behind one favorable average.

## CPU experiment with a FlashAttention-3 model

The [Attention model workflow](../.github/workflows/attention-model.yml)
asks whether the H100 model in [GTSim](https://github.com/SJTU-ReArch-Group/GTSim/tree/45a996c1585e60e98194057d94f7e664d41150ba)
distinguishes the three KV layouts above. It builds the pinned upstream source
on a Linux CPU and checks its reference outputs before running the comparison.
Open **Actions → Attention model → Run workflow** and read the run summary.

Hold batch at 1, query heads at 32 and head dimension at 128. For each of
128 and 512 tokens, compare 32, 8 and 1 KV heads. The
[FA3 builder](https://github.com/SJTU-ReArch-Group/GTSim/blob/45a996c1585e60e98194057d94f7e664d41150ba/workloads/fa3/fa3_h100.cpp)
assigns a shared K/V matrix identity to each group of query heads. The
number of unique K/V elements falls by factors of 4 and 32. This alone
does not tell us how many loads reach memory or how long a kernel takes.

The [2026-12-29 CPU run](https://github.com/lmontigny/kevolve/actions/runs/52498077494/job/162412682680)
reproduced both upstream cycle counts and produced the following results.

| Tokens | Graph nodes per topology | MHA model cycles | GQA model cycles | MQA model cycles |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 15,872 | 7,664 | 7,353 | 7,353 |
| 512 | 224,768 | 19,270 | 18,769 | 18,624 |

At 128 tokens, GQA and MQA tied despite an eightfold difference in distinct
KV elements. At 512 tokens the gap was 145 model cycles. Graph size stayed
constant within each row. This makes KV storage alone a poor proxy for the
work in this model.

These are simulated cycles for a hand-written H100 graph. The
[public release](https://github.com/SJTU-ReArch-Group/GTSim/blob/45a996c1585e60e98194057d94f7e664d41150ba/docs/release-scope.md)
has no general CUDA frontend or Blackwell FA4 builder. It cannot verify
kevolve's attention candidate or predict performance on Ada, B300 or Rubin.
The experiment produces no search score or hardware benchmark.

## Primary references

- [FlashAttention](https://arxiv.org/abs/2205.14135) and
  [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [Official FlashAttention implementation and hardware support](https://github.com/Dao-AILab/flash-attention)
- [FlashAttention-3](https://arxiv.org/abs/2407.08608)
- [FlashAttention-4](https://arxiv.org/abs/2603.05451)
- [Multi-Query Attention](https://arxiv.org/abs/1911.02150)
- [Grouped-Query Attention](https://arxiv.org/abs/2305.13245)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [FlashInfer](https://arxiv.org/abs/2501.01005)
- [DeepSeek-V2 / Multi-head Latent Attention](https://arxiv.org/abs/2405.04434)
- [Native Sparse Attention](https://arxiv.org/abs/2502.11089)
- [NVIDIA cuDNN attention support](https://docs.nvidia.com/cudnn/latest/operations/Attention/)
