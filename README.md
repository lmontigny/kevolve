# kevolve

`kevolve` is a lightweight, open-source educational experiment in evolutionary
GPU kernel optimization. Its goal is to understand how kernel transformations,
compiler output, and hardware performance relate, not to build a commercial
product or service.

It keeps candidate generation, evaluation, population selection, and experiment
history separate so each part can be replaced independently.

Milestone 1 is complete: the project runs a deterministic mock evaluator on
macOS or any machine without CUDA. Mock scores are synthetic cost units, never
GPU timings. Milestone 2 is in progress: its first slice can invoke `nvcc` and
record compilation diagnostics, while fixed correctness and CUDA-event
benchmarking are still required before compiled candidates can enter the CUDA
population.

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

This command records compiler output but deliberately reports correctness and
benchmarking as `not_run`.

The experimental attention scaffold can be exercised the same way:

```bash
kevolve optimize kernels/attention --iterations 30 --population 5
```

It contains a deliberately slow baseline that supports MHA, GQA, and MQA
through the number of query and KV heads. It has not been GPU-benchmarked.

## Status

- Deterministic mock evaluator and evolutionary search: implemented and tested.
- RMSNorm candidate scaffold: implemented.
- MHA/GQA/MQA attention candidate scaffold: implemented.
- CUDA candidate compilation and failure capture: implemented.
- CUDA correctness and benchmark harnesses: not yet implemented.
- LLM mutation provider and compiler feedback: not yet implemented.

See [PROJECT.md](PROJECT.md), [PLAN.md](PLAN.md),
[STATUS.md](STATUS.md),
[the compiler-level and benchmark note](docs/compiler-levels-and-benchmarks.md),
[the kernel optimization research landscape](docs/kernel-optimization-landscape.md),
and [the attention design note](docs/attention-landscape.md) for details.

The static project website source lives in [`website/`](website/).

## License

Apache License 2.0. See [LICENSE](LICENSE).
