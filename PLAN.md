# Implementation plan

See the [current milestone and validation status](STATUS.md) for progress.

## Milestone 1 — Local search foundation

- Establish a lightweight Python package and `kevolve` CLI.
- Define candidate, mutation generator, evaluator, result, population, and run
  record models.
- Implement a deterministic mutation generator suitable for local smoke tests.
- Implement a deterministic mock evaluator whose output is explicitly marked as
  synthetic and does not depend on Python's randomized hash function.
- Implement selection over a population of at most five successful candidates.
- Persist every attempt, successful or failed, in versioned JSON history files.
- Add an RMSNorm example candidate, while keeping fixed harness assets outside
  generated candidate control.
- Test CLI parsing, determinism, selection, failures, limits, and persistence on
  macOS without CUDA.

Exit criteria: all milestone-1 tests pass, the target CLI works with the mock
backend, and a review finds no unresolved correctness, boundary, or scope issue.

Completion note (2026-12-25): 12 local tests pass, the CLI smoke test writes explicitly
labelled mock results, and the review found no unresolved milestone-1 issues.

## Attention exploration scaffold

Status: complete (2026-12-25)

- Document current dense, grouped-query, multi-query, paged, latent, and sparse
  attention approaches and their relevance to Ada (`sm_89`).
- Add a slow source baseline parameterized across MHA, GQA, and MQA.
- Keep the attention correctness and benchmark harness deferred to milestone 2;
  do not report mock scores as attention performance.

## Milestone 2 — CUDA evaluator and fixed harness

- Add `nvcc` compilation for `sm_89` with captured diagnostics. Implemented in
  the compilation-only evaluator slice; compiled candidates receive no score
  and cannot enter the active population.
- PR #5 exercises the real CUDA compiler in GPU-free CI and archives PTX and
  raw assembler diagnostics. Structured feedback remains in milestone 4.
- Implemented the opt-in RMSNorm checker with five fixed and four seeded
  held-out cases, a CPU reference and fixed tolerances. Validate passing
  and failing kernels on hardware.
- Exercise the checker in a separate [simulation experiment](docs/gpu-simulators.md)
  with a no-op negative control. Keep simulated results outside the population.
- Screen generated RMSNorm kernels with an opt-in compilation or verification
  gate. The [first complete sweep](https://github.com/lmontigny/kevolve/actions/runs/52507586655)
  covered the serial baseline and all 32 configurations on three simulated profiles.
  The physical T4 check is documented in the [hardware experiment](docs/modal-t4.md).
- The [GPU-free evaluation note](docs/gpu-free-evaluation.md) finds no
  simulator that yields `sm_89` timings. Simulator counters may later drive
  feedback or an `estimated` cost model. Performance still needs hardware.
- Implemented opt-in hardware ranking using the median of 11 CUDA-event
  samples after warm-up. The Modal runner exercises the same checker on
  [T4](docs/modal-t4.md), [H100 and B200](docs/modal-h100-b200.md).
- Version 2 histories include host and toolchain metadata, GPU information,
  checker digests and per-candidate timing samples for measured runs.
- Repeat the T4 experiment on the original RTX 4070 Super target.

## Milestone 3 — LLM-guided evolution

- The first bounded generator supports a seeded policy and an optional Ollama
  selector. It supplies parent source, remaining choices and evaluation feedback.
  A model can select only an index into the allowed configurations. Errors
  consume a recorded attempt and the next iteration keeps a passing parent.
- [Paired H100 experiment](docs/paired-search.md) completed on 2026-12-30.
  Qwen2.5-Coder and seeded search selected identical winners across four
  seeds at four proposals each. No model advantage was established.
- Next, test bounded edits to a single CUDA device-code region (#16).
  Keep the fixed harness independent of proposed edits.
- The optional selector receives the measured parent median when available.
  Test broader transformations while preserving the separation between
  candidate source and the trusted harness.

## Future Python kernel frontends

The [Triton and Helion plan](docs/python-kernel-dsls.md) starts with
RMSNorm correctness parity in Triton, then compares a fixed Helion lowering
under the same measurement budget. Track this separately in
[#23](https://github.com/lmontigny/kevolve/issues/23). CUDA remains the
reference for the current milestone.

## Milestone 4 — Compiler feedback

- Capture PTX and structured `ptxas` data: registers, static/dynamic shared
  memory, stack usage, and spills.
- Feed concise compiler feedback into mutation requests.
- Retain raw diagnostics for later inspection.

## Milestone 5 — Reproducible benchmarks and documentation

- Pin and document software, driver, compiler, GPU, clock/power, and workload
  conditions.
- Add repeatable benchmark commands and machine-readable result export.
- Document RMSNorm usage, extension points, safety boundaries, and limitations.
- Add Softmax and SwiGLU only after the RMSNorm workflow is reproducible.
