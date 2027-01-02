# kevolve

See [PLAN.md](PLAN.md) for milestones, priorities and future work.

`kevolve` is a small open-source system for evolving faster GPU kernels. Given a
known-correct CUDA kernel and a fixed workload harness, it asks a mutation
generator for candidate implementations, evaluates them, and retains a small
population of the best successful candidates.

The design is inspired by AlphaEvolve, but deliberately narrow: a Python CLI and
search engine orchestrate CUDA C++ candidates, compilation, correctness checks,
hardware timing, and persistent experiment records. The purpose is educational:
understand how kernel optimization works, inspect generated code, and explain
hardware performance through reproducible experiments. There is no plan to
productize or sell the system.

## Goals

- Study the relationship between kernel transformations, compiler output, and
  measured hardware performance.
- Optimize an existing kernel without allowing generated code to alter the
  correctness or benchmark harness.
- Keep mutation generation, candidate evaluation, selection, and persistence
  separate and replaceable.
- Record every evaluation, including generation failures, compiler failures,
  incorrect candidates, and successful candidates.
- Keep at most five successful candidates in the active population.
- Support development and deterministic tests on machines without CUDA.
- Make benchmark results reproducible and clearly distinguish real hardware
  measurements from mock scores.
- Begin with CUDA while keeping backend-specific behavior behind interfaces so
  Triton, PTX, and HIP can be added later.

## Non-goals for the MVP

- A commercial offering or a production-grade optimization service.
- A web UI, service, database, distributed scheduler, or training framework.
- Letting an LLM rewrite test, correctness, or timing infrastructure.
- Claiming performance based on mock evaluation.
- Optimizing multiple workloads before the RMSNorm path is sound.

## Workload contract

A workload is a directory such as `kernels/rmsnorm`. Candidate source and fixed
harness assets are separate. Mutation generators receive candidate source and
evaluation feedback; they do not receive write access to the workload. The
evaluator owns compilation and execution and treats the harness as immutable
input.

RMSNorm is the first end-to-end workload. An experimental attention
candidate covers MHA, GQA and MQA topology for local search development.
It has no fixed CUDA harness yet.

## Core concepts

- **Candidate**: immutable source plus identity and lineage metadata.
- **Mutation generator**: proposes a candidate from a parent and prior feedback.
- **Evaluator** — returns a structured success or failure result. Mock mode
  supports local development. The CUDA evaluator compiles candidates and can
  verify or benchmark RMSNorm with the installed host checker.
- **Evolution engine**: generates, evaluates, records, ranks, and selects.
- **Experiment history**: append-only JSON records for an optimization run.
  Version 2 adds an `environment` block: interpreter and OS, plus the
  evaluator's own description (for CUDA: `nvcc` release, `nvidia-smi` GPU,
  driver and compute capability, target architecture and fixed-harness
  SHA-256 digests). Host names, user names and tool paths are omitted.

Hardware runs rank only candidates that pass verification and return a valid
CUDA-event sample set. The score is median milliseconds per launch at one
fixed shape. The trusted evaluator selects from three
[fixed cases](kernels/rmsnorm/harness/README.md#hardware-timing) and checks
the timing receipt against that selection. The CLI keeps the original
1,024 × 4,096 case. Compare each device and shape separately. Compile-only,
verification-only and simulation results supply no hardware fitness score.
The optional Modal runner invokes the same CUDA evaluator on a T4, H100 or B200.
It is outside the Python package and requires explicit invocation.

The separate [library comparison](docs/rmsnorm-baselines.md) uses CUDA
graph replay to compare PyTorch and a pinned set of CUDA implementations
on the same GPU. No generated source from previous experiments can run
there. Historical search reports supply only candidate IDs for replay.
These timings never enter direct-launch histories or the active population.

The [profiling study](docs/rmsnorm-profile.md) adds trusted, named launch
controls for that experiment only. Two 16-warp controls use 512 threads.
The CLI checker and ordinary library study retain 256 threads. Timings
come from unprofiled graph replay. Activity traces and optional hardware
counters have independent availability flags and supply no fitness score.

## Target command

```text
kevolve optimize kernels/rmsnorm --iterations 30 --population 5
```

The population argument is validated in the range 1 through 5.

## Development principles

- Python for orchestration; CUDA C++ for kernels and the fixed harness.
- Standard-library-first implementation with minimal dependencies.
- Stable identifiers and seeded deterministic behavior where practical.
- Atomic history writes so interrupted runs do not leave malformed JSON.
- No generated benchmark numbers are represented as GPU measurements.
