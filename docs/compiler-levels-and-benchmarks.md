# Compiler-level exploration and benchmark landscape

This note records where kevolve can operate in the GPU compilation stack and
which external benchmarks are useful for evaluating its progress. It is a
design reference, not a claim that the current milestone implements every
level shown below.

## 1. Goal

Kevolve starts from an existing kernel and searches for a faster implementation
while a fixed evaluator enforces correctness and measures performance. The
compiler level determines the mutation surface: higher levels expose larger
algorithmic changes, while lower levels expose more hardware-specific control
at the cost of portability and a much larger correctness burden.

## 2. At which compiler level should kevolve operate?

![GPU compiler levels, from PyTorch graphs to native GPU execution](assets/compiler-levels.png)

The supplied diagram highlights two promising exploration regions:

- **MLIR, Triton IR, and LLVM IR** for layouts, vectorization, scheduling, and
  memory transformations.
- **PTX** for instruction choice, memory operations, register usage, and tensor
  core access.

The levels are complementary rather than mutually exclusive. Source-level CUDA
is the practical MVP mutation surface; IR, PTX, and SASS are initially most
valuable as feedback that explains why a candidate compiled well or poorly.

## 3. Recommended boundary for kevolve

For the first complete RMSNorm workflow, kevolve should mutate **CUDA C++** and
observe the lower layers:

1. Generate a CUDA C++ candidate in the candidate-only source boundary.
2. Compile it with `nvcc` for the target architecture (`sm_89` initially).
3. Capture PTX and structured `ptxas` diagnostics such as registers, shared
   memory, stack usage, and spills.
4. Optionally inspect SASS to confirm which instructions were emitted.
5. Accept performance evidence only from the fixed correctness and CUDA-event
   benchmark harness on real hardware.

This keeps the initial system small and understandable while preserving clean
extension points for future Triton, compiler-IR, direct PTX, and HIP backends.

## 4. What each level can search

| Level | Useful search space | Main risk |
| --- | --- | --- |
| PyTorch / FX graph | Fusion and algebraic rewrites | Too far from instruction-level effects |
| Triton / CUDA / CuTe | Algorithms, tiling, parallelization, fusion | Compiler behavior can hide the cause of a result |
| MLIR / Triton IR / LLVM IR | Layouts, vectorization, scheduling, memory transforms | Toolchain complexity and unstable internal interfaces |
| PTX | Explicit instructions, memory operations, register pressure, tensor-core paths | Architecture coupling and difficult validation |
| SASS | Verify actual instructions and scheduling | Not a suitable portable authoring interface for the MVP |

## 5. Evaluation implications

- The generated candidate must never be able to modify or select the
  correctness and timing harness.
- PTX, register counts, spills, and SASS are compiler feedback, not performance
  results. Only measured GPU execution is a benchmark result.
- Architecture-specific results must identify the GPU, CUDA toolkit, driver,
  compile target, clocks or power policy, workload shapes, data types, warmups,
  repetitions, and numerical tolerances.
- Lower-level search increases the chance of narrow or adversarial solutions,
  so hidden shapes, varied inputs, memory-safety checks, and isolated execution
  become increasingly important.
- Results from Blackwell-specific benchmarks cannot be presented as evidence
  for Ada (`sm_89`) performance without rerunning an applicable workload and
  harness on the target hardware.

## 6. Benchmarks worth looking at

| Benchmark | What it measures | Relevance to kevolve |
| --- | --- | --- |
| [KernelBench](https://github.com/ScalingIntelligence/KernelBench) | Correctness and speed of generated GPU kernels over 250 PyTorch workloads, commonly summarized with the `fast_p` metric | A broad comparison point for source-level kernel generation and iterative execution feedback |
| [PTXBench](https://arxiv.org/abs/2608.17379) | Whether models can generate and refine architecture-specific CUDA/PTX using compilation, sanitization, correctness, instruction-use, and performance feedback | A direct reference for a future PTX mutation backend and architecture-aware prompts |
| [NVIDIA SOL-ExecBench](https://research.nvidia.com/benchmarks/sol-execbench/blog/introducing-sol-execbench) | Correctness and proximity to analytically derived hardware speed-of-light bounds on real B200 hardware | A strong model for reproducible harnesses and hardware-grounded scoring; its Blackwell workloads and bounds are not directly transferable to the RTX 4070 Super |
| [NVIDIA ComputeEval](https://developer.nvidia.com/blog/announcing-computeeval-an-open-source-framework-for-evaluating-llms-on-cuda/) | CUDA code-generation correctness across parallel-programming tasks, with compilation and sandboxed execution | Useful for testing CUDA generation reliability and verification breadth; less focused on peak kernel performance than the other three |

### Suggested use by phase

- **Milestones 1–2:** borrow ComputeEval's emphasis on compilation and robust
  correctness, and KernelBench's separation of reference semantics from
  candidate implementations.
- **Milestones 3–4:** compare the evolutionary feedback loop with KernelBench's
  iterative setting and PTXBench's architecture-specific feedback.
- **Milestone 5:** adopt the reproducibility lessons of SOL-ExecBench—isolated
  execution, controlled timing, multiple workloads, and explicit hardware
  metadata—while defining bounds and baselines appropriate to `sm_89`.

No benchmark result is recorded here. Any future kevolve comparison must be run
on the named hardware using the benchmark's prescribed evaluator.
