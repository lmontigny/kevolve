# kevolve

`kevolve` is a lightweight, open-source evolutionary optimizer for GPU kernels.
It keeps candidate generation, evaluation, population selection, and experiment
history separate so each part can be replaced independently.

The current implementation is milestone 1: it runs a deterministic mock
evaluator on macOS or any machine without CUDA. Mock scores are synthetic cost
units, never GPU timings. Real `nvcc` compilation, fixed correctness harnesses,
and CUDA-event benchmarking are planned next.

## Try it locally

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
kevolve optimize kernels/rmsnorm --iterations 30 --population 5
```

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
- CUDA correctness and benchmark harnesses: not yet implemented.
- LLM mutation provider and compiler feedback: not yet implemented.

See [PROJECT.md](PROJECT.md), [PLAN.md](PLAN.md),
[the compiler-level and benchmark note](docs/compiler-levels-and-benchmarks.md),
and [the attention design note](docs/attention-landscape.md) for details.

## License

Apache License 2.0. See [LICENSE](LICENSE).
