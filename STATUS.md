# Current status

Updated: 2026-12-29

## Current milestone

Milestone 2 — CUDA evaluator and fixed RMSNorm harness.

## Completed

- Milestone 1 local search foundation.
- Deterministic mock evaluator and persistent JSON experiment history.
- RMSNorm baseline and MHA/GQA/MQA attention scaffold.
- Compile-only CUDA evaluator for configurable architectures, merged in PR #1.
- Fixed RMSNorm checker, CPU reference and opt-in CUDA verification path.
- 28 tests passing locally without a GPU.
- [GitHub CI](https://github.com/lmontigny/kevolve/actions/workflows/ci.yml)
  for Linux and macOS, package checks, mock CLI and CodeQL scans.
- Static project website source and owner-private deployment.

## In progress

- RMSNorm correctness checks await validation on NVIDIA hardware.

## Next

- Run [the RMSNorm smoke check](kernels/rmsnorm/harness/README.md) on the RTX
  4070 Super. Confirm that the baseline passes and a broken kernel fails.
- Add CUDA-event timing only after correctness passes.

## Blockers and limits

- No NVIDIA GPU is available in the current macOS development environment.
- Real `sm_89` compilation has not yet been validated.
- No real GPU benchmark result has been recorded.
- CUDA candidates have no timing score and cannot enter the active population.

## Later

- LLM-guided mutation generation.
- PTX, `ptxas`, register, shared-memory, and spill feedback.
- Softmax and SwiGLU workloads.
- Triton and direct PTX backends after the CUDA workflow is reproducible.

## Latest validation

```text
28 tests pass on macOS
mock search: available
CUDA compilation path: implemented, mocked locally
RMSNorm CPU reference: tested
CUDA correctness: implemented, GPU run pending
CUDA benchmark: not run
```
