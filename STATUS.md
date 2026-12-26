# Current status

Updated: 2026-12-26

## Current milestone

Milestone 2 — CUDA evaluator and fixed RMSNorm harness.

## Completed

- Milestone 1 local search foundation.
- Deterministic mock evaluator and persistent JSON experiment history.
- RMSNorm baseline and MHA/GQA/MQA attention scaffold.
- Compile-only CUDA evaluator for configurable architectures, merged in PR #1.
- Twenty-two tests passing on macOS without CUDA.
- Static project website source and owner-private deployment.

## In progress

- No implementation work is currently active.

## Next

- Build the immutable RMSNorm correctness harness.
- Execute the first real `nvcc` compilation on a CUDA machine.
- Add CUDA-event timing only after correctness passes.

## Blockers and limits

- No NVIDIA GPU is available in the current macOS development environment.
- Real `sm_89` compilation has not yet been validated.
- No real GPU benchmark result has been recorded.
- Compiled-only candidates cannot enter the active evolutionary population.

## Later

- LLM-guided mutation generation.
- PTX, `ptxas`, register, shared-memory, and spill feedback.
- Softmax and SwiGLU workloads.
- Triton and direct PTX backends after the CUDA workflow is reproducible.

## Latest validation

```text
22 tests pass on macOS
mock search: available
CUDA compilation path: implemented, mocked locally
CUDA correctness: not run
CUDA benchmark: not run
```
