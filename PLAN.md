# kevolve plan

Build a GPU kernel research agent that can take a working kernel, propose a
change, verify it, measure it and explain the result. The test is whether it
can repeatedly beat a strong baseline under a fixed evaluation budget.

## Seven stages

| Stage | Milestone | State | Goal |
| --- | --- | --- | --- |
| 1 | Evolutionary search | Complete | Run deterministic mock searches on a Mac, retain up to five successful candidates and record every attempt. |
| 2 | CUDA execution and verification | Complete | Compile with nvcc, check RMSNorm against a fixed CPU reference and rank correct kernels by CUDA-event time. |
| 3 | LLM-generated kernel modifications | Complete | Compare model-guided and seeded search, then verify a model-written CUDA expression on H100. |
| 4 | Compiler feedback | Complete | Compare seeded, timing-only and compiler-guided RMSNorm search under equal budgets on block and vector kernels. |
| 5 | Hardware-aware optimization | In progress | Test the non-aliasing CUDA variant across all three RMSNorm shapes on H100 and B200 before adding it to search. |
| 6 | Algorithmic exploration | Planned | Compare algorithms, fusion and Python kernel frontends against strong CUDA baselines under equal budgets. |
| 7 | Autonomous kernel discovery | Planned | Give the agent a kernel, a target GPU and a budget. Have it choose what to try and produce a reproducible explanation of the result. |

## Compiler feedback and broader CUDA edits

On H100, Qwen2.5-Coder and seeded search picked the same winning source in
[all four paired trials](docs/paired-search.md). A [model-written reduction](docs/rmsnorm-source-edits.md)
passed verification, but its two measurements were slightly slower and the
sample ranges overlapped. The [compiler comparison](docs/rmsnorm-source-edits.md#compiler-comparison)
confirmed a shorter addition dependency chain in PTX and SASS. Register
count, shared memory and spills were identical. The resource summary
alone cannot distinguish these two kernels.

[PR #29](https://github.com/lmontigny/kevolve/pull/29) completed
[#18](https://github.com/lmontigny/kevolve/issues/18). CUDA runs now record
per-kernel resource usage and include a compact summary in model prompts.
The `--artifacts` option saves compiler logs and PTX by source ID and architecture.

The [three-way H100 experiments](docs/feedback-search.md) showed no clear
advantage from compiler feedback. A new vector template with input reuse
beat the block baseline on all six seeded repeats. Seeded search tried that
configuration first every time, so the result leaves the value of model
guidance open. With [balanced proposal order](docs/rmsnorm-transfer.md),
seeded search found faster vector kernels in five of six H100 trials.
All three policies kept the block start on every B200 trial. Neither
device showed a clear advantage for Qwen.

The [fixed-source comparison](docs/rmsnorm-transfer.md) found that the
winner changed with both shape and GPU. At 1,024 × 4,096 the vector source
won on H100 and lost on B200. At 2,048 × 2,048 it won on both. At width
4,095 it lost on both. Keep all three shapes as separate measurements.

In the [CUDA graph study](docs/rmsnorm-baselines.md), a full CUDA sweep
beat compiled PyTorch in four cases. B200 at 1,024 × 4,096 favored
PyTorch and B200 at 2,048 × 2,048 was a near tie. The [profiling study](docs/rmsnorm-profile.md)
narrowed the B200 gap with `__restrict__` on separate input, weight and
output buffers. Matching PyTorch's thread count slowed the CUDA kernel.

## Hardware and reproducibility

Use RMSNorm until the comparison is repeatable. Pin toolchain and environment,
record the driver, hardware, precision, shapes and clock or power conditions,
and export machine-readable results with reproduction commands. Keep JIT and
compilation costs separate from steady-state kernel latency.

- **Validate the pointer contract.** Compare block and restricted sources
  at 1,024 × 4,096, 2,048 × 2,048 and 1,024 × 4,095 on both devices.
  Require separate input, weight and output buffers. Preserve the existing
  baseline and compare direct launches separately from CUDA graphs.
- **Controlled changes.** Investigate the remaining B200 gap by isolating
  cache hints and reduction strategy. Compare a specialized library where
  the FP32 contract allows.
- **Search quality.** Compare fresh model choices with a feedback-driven
  conventional optimizer under equal budgets. Track model and compilation
  cost separately. The existing Kernel Tuner experiment uses random
  sampling and replays historical model choices.
- **Device transfer.** Repeat the [T4 sweep](docs/modal-t4.md) on a physical
  RTX 4070 Super in [#19](https://github.com/lmontigny/kevolve/issues/19)
  when available. Start with the same FP32 1,024 × 4,096 case and source IDs.
  Compare rankings with [H100 and B200](docs/modal-h100-b200.md) and report
  additional shapes separately. Include the vector winner `16cbe20ee5a34b63`
  and block baseline `3579dad74c53b3ed` in the comparison.
- **Profiling.** Repeat the counter collection on a host with Nsight Compute
  access to test hypotheses about memory traffic, occupancy and stalls.
  Confirm each improvement with the fixed timing protocol. Mock scores,
  [simulation](docs/gpu-simulators.md) and compiler metrics never count as
  hardware measurements.
- **Optional simulation study.** Compare simulator counters and estimated
  costs against physical timings before using them to guide search. Keep
  simulated and estimated results out of hardware rankings.

Document the RMSNorm commands, safety boundaries, extension points and
limitations alongside the repeatable benchmark.

## Python kernel DSLs

Deferred work is grouped under [#23](https://github.com/lmontigny/kevolve/issues/23).
Keep CUDA C++ as the reference. The [Triton and Helion examples](docs/python-kernel-dsls.md)
illustrate the same operation at two levels. Neither frontend is implemented.

1. [Triton correctness · #25](https://github.com/lmontigny/kevolve/issues/25).
   Start with one program per row. Share the trusted fixtures and reference,
   adapt the launch, and check tails, NaN prefill, public and held-out cases
   and negative controls. Withhold scores until timing parity is established.
2. [Triton search · #26](https://github.com/lmontigny/kevolve/issues/26).
   Compare a full row with streaming column tiles on H100. Sweep tile size
   and warps. Use identical input buffers, precision, stream, warm-up, sample
   counts and winner repeats. Measure the CUDA baseline through the same path.
   Disable [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
   or count every configuration against the budget.
3. [Helion parity · #27](https://github.com/lmontigny/kevolve/issues/27).
   Lower a fixed [Helion configuration](https://helionlang.com/api/config.html)
   to Triton. Inspect emitted code and launch count. Exclude fallbacks and
   extra launches from single-kernel comparisons. Disable
   inner tuning or charge every configuration it tries to the search budget.
4. [Residual fusion · #28](https://github.com/lmontigny/kevolve/issues/28).
   Define which outputs must be returned and time the entire fused and
   unfused operations. Keep this ranking separate from standalone RMSNorm.

## From RMSNorm to autonomous search

After reproducible RMSNorm, add **Softmax** for stable reductions and
**SwiGLU** for element-wise fusion. Then study fused residual RMSNorm,
RoPE, quantized GEMV, tiled attention and MoE scheduling. Each new workload
needs its own fixed reference and timing contract. The existing
[attention scaffold](kernels/attention/README.md) covers MHA, GQA and MQA
for local development. It has no hardware benchmark yet.

Start by changing CUDA source and inspecting PTX and SASS. Compare Triton
and Helion for higher-level changes, then investigate compiler IR or PTX
edits where measurements justify them. The eventual agent should select
a level, propose an algorithm, test it in isolation and explain when a
change helps or fails. Judge progress by three questions.

- Does it beat conventional tuning with the same number of evaluations?
- Do the gains transfer across GPU architectures and unseen shapes?
- Can it match or beat strong PyTorch, Triton or specialized implementations
  under the same correctness and timing conditions?

[Measured results and limitations](STATUS.md) · [Issues and PRs](https://github.com/lmontigny/kevolve/issues/15)
