# kevolve

`kevolve` is a lightweight, open-source educational experiment in evolutionary
GPU kernel optimization. Its goal is to understand how kernel transformations,
compiler output, and hardware performance relate, not to build a commercial
product or service.

It keeps candidate generation, evaluation, population selection, and experiment
history separate so each part can be replaced independently.

Milestone 1 is complete: the project runs a deterministic mock evaluator on
macOS or any machine without CUDA. Mock scores are synthetic cost units, never
GPU timings. Milestone 2 adds CUDA compilation and optional RMSNorm verification.
Hardware validation and CUDA-event timing are still pending.

## Try it locally

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
kevolve optimize kernels/rmsnorm --iterations 30 --population 5
```

### Developing on an Apple Silicon Mac

Use the MacBook CPU to develop the CLI, search engine, persistence, mutation
logic, and deterministic tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
kevolve optimize kernels/rmsnorm --backend mock --iterations 30 --population 5
```

Apple Silicon GPUs run Metal rather than CUDA, so they cannot compile or execute
the CUDA backend and cannot predict RTX 4070 Super timings. A future Metal
backend could be useful for portability research, but it would be a separate
target with separate results. When `nvcc` is available on a CUDA machine, the
current compile-only check is:

```bash
kevolve optimize kernels/rmsnorm \
  --backend cuda --architecture sm_89 --iterations 0
```

This records compiler output and leaves correctness and timing as `not_run`.

### Checking RMSNorm on an NVIDIA GPU

On a Linux CUDA machine, run the fixed checker against the baseline with

```bash
kevolve optimize kernels/rmsnorm --backend cuda --architecture sm_89 \
  --iterations 0 --verify-rmsnorm
```

The [checker guide](kernels/rmsnorm/harness/README.md) covers prerequisites,
cases, tolerances and a negative control. A `verified` result has no timing
score and stays outside the search population.

For a mock run of the experimental attention scaffold, use

```bash
kevolve optimize kernels/attention --iterations 30 --population 5
```

It contains a deliberately slow baseline that supports MHA, GQA, and MQA
through the number of query and KV heads. It has not been GPU-benchmarked.

## CI and code review

[GitHub Actions](https://github.com/lmontigny/kevolve/actions/workflows/ci.yml)
runs the tests on Linux and macOS for pull requests to `main` and pushes to
`main`. Both jobs exercise the C++17 reference, check that the installed package
contains the fixed harness and run the mock CLI. GPU validation remains a
[separate hardware check](kernels/rmsnorm/harness/README.md).

CodeQL scans Python, C/C++ and GitHub Actions for security issues. Review
numerical correctness and CUDA changes separately using the
[review checklist](.github/pull_request_template.md). Where GitHub Copilot
review is available, request it with `gh pr edit <number> --add-reviewer @copilot`.

## Status

- Deterministic mock evaluator and evolutionary search: implemented and tested.
- RMSNorm candidate scaffold: implemented.
- MHA/GQA/MQA attention candidate scaffold: implemented.
- CUDA candidate compilation and failure capture: implemented.
- RMSNorm correctness checker implemented, awaiting GPU validation.
- CUDA-event timing still pending.
- LLM mutation provider and compiler feedback: not yet implemented.

See [PROJECT.md](PROJECT.md), [PLAN.md](PLAN.md),
[STATUS.md](STATUS.md),
[the compiler-level and benchmark note](docs/compiler-levels-and-benchmarks.md),
[the kernel optimization research landscape](docs/kernel-optimization-landscape.md),
and [the attention design note](docs/attention-landscape.md) for details.

The static project website source lives in [`website/`](website/).

## License

Apache License 2.0. See [LICENSE](LICENSE).
