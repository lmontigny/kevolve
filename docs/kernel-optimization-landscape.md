# GPU kernel optimization: state of the art and related work

Reviewed: 2026-12-26 (based on the December 25 research discussion).

## 1. Purpose and scope

Kevolve is an educational, open-source experiment inspired by AlphaEvolve. The
objective is to understand **how GPU kernel optimizations work**, how kernels
change from source to machine code, and how an evolutionary search can discover
and evaluate those changes. This is not a commercial product, service, or an
attempt to compete with industrial kernel-generation systems.

The projects below are useful references rather than a competitive ranking.
They operate at different levels of the stack, use different hardware and
evaluation budgets, and do not all solve the same problem. Published numbers
are results reported by their authors, not results measured by kevolve.

See also [compiler levels and benchmarks](compiler-levels-and-benchmarks.md)
and [attention landscape](attention-landscape.md).

## 2. Why this problem matters

The expensive part of modern AI systems is often moving and processing large
amounts of data on accelerators. GPU kernels translate operations such as
normalization, attention, and matrix multiplication into parallel execution.
A kernel's performance depends on the operation, input shapes, dtype, memory
layout, hardware architecture and software/compiler version.

There are many distinct optimization decisions: thread/block mapping, tile
sizes, coalesced accesses, vectorization, reduction strategy, shared-memory
layout, register usage, pipelining, and fusion. The best combination can change
when the shape or GPU changes. A fast kernel in isolation is not necessarily
the best choice inside an end-to-end model.

This explains the broad interest from hardware vendors, AI labs, compiler
developers and inference providers. LLM-guided search is particularly natural
here because candidate programs can be compiled, checked and timed against an
explicit objective. It does not remove the need for independent verification.

## 3. Related work: evolutionary and agentic kernel optimization

| Project / paper | Main search target and approach | What to learn for kevolve |
| --- | --- | --- |
| [AlphaEvolve (Google DeepMind)](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) ([paper](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/AlphaEvolve.pdf), [code](https://github.com/google-deepmind/alphaevolve)) | General evolutionary program search guided by LLM proposals and external evaluators; includes optimization of Pallas matmul tiling heuristics. | Population-based search, evaluation feedback, lineage, and reusable heuristics rather than only single programs. |
| [KernelAgent / KernelFalcon (Meta/PyTorch)](https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/) ([code](https://github.com/meta-pytorch/KernelAgent)) | Hardware-guided iterative Triton kernel generation and optimization, with separate validation and profiling roles. | Structure compiler errors and hardware measurements as feedback; keep correctness separate from search. |
| [KernelEvolve (Meta)](https://arxiv.org/abs/2512.23236) | Graph-based agentic search over kernels for heterogeneous accelerators, with platform-specific knowledge and reusable optimization patterns. | Separate hardware knowledge from the search policy; compare how transformations transfer across devices. |
| [CUDA Agent](https://arxiv.org/abs/2602.24286) | Agentic reinforcement learning for CUDA C++ generation using a verified execution environment. | Reward design, reliable evaluation, and the difference between runtime search and training a specialized model. |
| [Kernel-Smith](https://arxiv.org/abs/2603.28342) | Evolutionary kernel generation combined with training on optimization trajectories. | Keep successful and failed parent-to-child transitions, not only final source. |
| [AutoKernel (RightNow AI)](https://github.com/RightNow-AI/autokernel) | Profiles PyTorch workloads and uses an agent to optimize expensive GPU kernels with verification. | Selecting kernels by real workload impact; independently checking model-level improvement. |
| [GEAK (AMD)](https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html) | Hardware-aware optimization of kernels and serving workloads using AMD-oriented backends. | Portability is an independent research dimension; assumptions specific to CUDA should stay inside the backend. |
| [KernelOPT](https://arxiv.org/abs/2609.30059) | Dispatch-aware agentic optimization of generated kernels from compiled models, retaining vendor-library calls and validating end-to-end behavior. | Do not indiscriminately replace highly tuned library kernels; account for the dispatch and surrounding model. |

For a small experiment, AlphaEvolve's evaluate-and-evolve loop is a useful
starting point. Kevolve does not need multiple agents, RL training, or a
serving platform to study that mechanism.

## 4. Related work: compilers, IR and PTX

| Project / paper | Search or compilation level | What to learn for kevolve |
| --- | --- | --- |
| [NVIDIA CompileIQ](https://developer.nvidia.com/cuda/compileiq) | Evolutionary search over NVIDIA compiler control options instead of rewriting kernels. | Compare source mutations against toolchain-level choices; a better compiler configuration may be sufficient. |
| [Mirage (OSDI 2025)](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi) | Multi-level tensor-program superoptimization across kernel, block and thread representations. | Structured transformations and search-space pruning; discover optimizations across more than one layer. |
| [CAKE: Compiler-Agent Co-Design](https://arxiv.org/abs/2608.12629) | Typed, hardware-explicit scheduling IR for agent-driven optimization. | Expose layouts, warp roles, memory movement, and synchronization in a structured representation rather than relying only on free-form source rewriting. |
| [AI as a Compiler](https://arxiv.org/abs/2609.36800) | LLM-driven lowering directly from Triton to PTX, with equivalence checking. | Compare conventional lowering to direct low-level generation; understand why verification becomes critical. |
| [KCert](https://arxiv.org/abs/2612.18795) | Search over formally verified MLIR-to-MLIR transformation passes. | Constrain the search to semantics-preserving transformations where possible. |
| [GPUDiff](https://research.birmingham.ac.uk/en/publications/finding-performance-regressions-in-gpu-compilers/) | Automated discovery of performance regressions in GPU compilers. | A change in code generation can be slower without breaking functionality; regression testing is a distinct problem. |

A few useful **reported research results** illustrate the range of approaches:

- The KernelAgent hardware-guided study reports an average 1.56x speedup over
  default `torch.compile` on 100 KernelBench Level-1 tasks on H100, with 65
  tasks faster than that baseline.
- *AI as a Compiler* reports 0.83x to 3.34x performance relative to autotuned
  Triton across its evaluated kernels on Ada, Hopper, and Blackwell, including
  cases where direct lowering was slower.
- CAKE reports a Flash-KMeans experiment on B200 where a structured IR search
  outperformed direct CUDA/PTX search at the same reported 80-million-token
  budget. That budget is far beyond kevolve's intended holiday experiments.
- KCert reports up to 1.42x geometric-mean speedup over `torch.compile` in its
  verified-pass experiments.

These results are not directly comparable: hardware, workloads, metrics,
baselines, correctness definitions and search budgets differ. None establishes
a universal best approach or implies that kevolve will achieve similar gains.

## 5. Other related layers (out of scope)

Systems such as [vLLM](https://github.com/vllm-project/vllm),
[SGLang](https://github.com/sgl-project/sglang),
[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM),
[BentoML LLM-Optimizer](https://github.com/bentoml/llm-optimizer), and
[NVIDIA AIConfigurator](https://github.com/ai-dynamo/aiconfigurator) address
serving, runtime and deployment configuration. [Microsoft Olive](https://github.com/microsoft/Olive)
and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) address
model-level compilation, compression, and quantization.

These are useful context but not kevolve's initial focus: we are studying
individual kernels and compiler output, not building a new serving engine,
quantization framework, or deployment configurator.

## 6. Concrete example: understanding RMSNorm

The starting point is the repository's
[RMSNorm candidate](../kernels/rmsnorm/candidate.cu). It deliberately assigns
one row to a block and lets only thread zero perform the reduction and output
loops. It is easy to understand but intentionally not a strong performance
baseline. For each row, it computes the mean of squared elements, takes the
reciprocal square root with epsilon, then multiplies each element by the
normalization factor and its weight.

A useful optimization sequence to study (proposals, not measured results):

| Step | Change in source | What to inspect |
| --- | --- | --- |
| 0 — serial | One active thread processes every column | Underutilized warps; serial work per row |
| 1 — parallel block | Threads process disjoint columns in a strided loop and combine partial sums | Parallel reduction, coalescing, shared memory and synchronization |
| 2 — warp reduction | Use warp shuffles for intra-warp partial sums and combine across warps when necessary | Shuffle instructions, barriers, shared-memory footprint |
| 3 — vectorized access | Load/store multiple contiguous values per thread when alignment and tail handling permit | PTX/SASS load/store width, register pressure, bandwidth |
| 4 — shape-specific choices | Vary block size, vector width and reduction strategy | Performance portability across widths and row counts |

Each alternative must preserve the same mathematical operation and agreed
numerical tolerance. Different summation orders may produce different
floating-point rounding, so numerical comparisons should account for that
rather than treating all variants as bitwise equivalent.

The goal is to explain **why** an optimization works or fails, not just to
obtain a lower benchmark number. For a reduction, fewer instructions or more
occupancy alone may not improve latency; actual measured performance decides.

## 7. Recommended experiment: compiler-aware evolutionary feedback

Start with CUDA C++ mutations. Treat PTX and SASS as feedback, not as the first
mutation surface. PTX is a virtual ISA; SASS is the native machine code emitted
by the NVIDIA toolchain. The two should not be conflated.

Once the fixed GPU evaluator works, run the same search on the same initial
kernel and workload with matched budgets:

| Experiment | Feedback supplied to the mutation generator |
| --- | --- |
| A — timing-only | Correctness status and measured execution time |
| B — compiler-aware | A plus compilation diagnostics, PTX excerpts, registers, spill and shared-memory data |
| C — profiling-aware (optional follow-up) | B plus selected measured hardware counters or bottleneck information |

Use the same model, prompt constraints, selection policy, and candidate budget.
Log token usage, compilation time, failures, measured latency, and lineage;
repeat searches with different seeds and evaluate the best candidates on held-out
shapes. Compare against a manually optimized or relevant library baseline when
available. Report negative results as well as improvements.

For each meaningful parent-to-child transition, retain:

- Candidate source and source diff, together with the proposed optimization.
- Compiler version, options, architecture and compiler output.
- Relevant PTX and SASS differences (when available).
- Numerical verification results and measured latency across test cases.
- A brief hypothesis explaining the result, labeled as such unless profiling
  or controlled experiments support it.

Use [KernelBench](https://github.com/ScalingIntelligence/KernelBench),
[PTXBench](https://arxiv.org/abs/2608.17379),
[NVIDIA SOL-ExecBench](https://github.com/NVIDIA/SOL-ExecBench) and
[NVIDIA ComputeEval](https://github.com/NVIDIA/compute-eval) as methodological
references, as discussed in [compiler levels and benchmarks](compiler-levels-and-benchmarks.md).
Blackwell-specific operations and published performance bounds are not
directly transferable to the Ada target (`sm_89`).

## 8. Priorities and guardrails

1. Finish the immutable RMSNorm correctness and timing harness before
   accepting any GPU candidate.
2. Build a small, inspectable mutation loop, then add compiler feedback.
3. Study successful and failed CUDA transformations and their generated code.
4. Explore direct PTX or Triton/IR mutations only after the CUDA workflow is
   sound. Keep the backend abstraction small.
5. Extend to attention, softmax, or SwiGLU after the first end-to-end result.

The current repository has a deterministic mock search, candidate scaffolds,
and a compile-only CUDA evaluator. It does **not** yet report verified GPU
performance or implement the full LLM feedback loop. The mock score must never
be interpreted as a hardware timing. Keep real generated code isolated from
the trusted evaluator, benchmark and correctness harness, and run it in a
controlled environment without secrets.

The success criterion is a reproducible, understandable experiment showing
how kernel source, compiler output and hardware measurements relate. It is
not commercial differentiation, a leaderboard position, or a claim of
state-of-the-art kernel performance.
