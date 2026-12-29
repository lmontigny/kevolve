# kevolve

`kevolve` is a lightweight, open-source educational experiment in evolutionary
GPU kernel optimization. Its goal is to understand how kernel transformations,
compiler output, and hardware performance relate, not to build a commercial
product or service.

It keeps candidate generation, evaluation, population selection, and experiment
history separate so each part can be replaced independently.

[Live tracker and review queue](https://github.com/lmontigny/kevolve/issues/15) ·
[Project website](https://www.lmontigny.com/kevolve/) ·
[Status on main](STATUS.md) ·
[Implementation plan](PLAN.md)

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

The [serial baseline](kernels/rmsnorm/candidate.cu) uses one thread per row.
The [block variant](kernels/rmsnorm/variants/block.cu) distributes columns
across 256 threads per row. Each warp reduces its sum of squares with
shuffles. The first warp combines the eight partial sums in shared memory,
then the whole block writes the normalized row. Both use the same fixed
launch and numerical tolerances. A hardware speedup remains unmeasured.

On a Linux CUDA machine, run the fixed checker against the baseline with

```bash
kevolve optimize kernels/rmsnorm --backend cuda --architecture sm_89 \
  --iterations 0 --verify-rmsnorm
```

To check the parallel kernel under identical conditions, run

```bash
kevolve optimize kernels/rmsnorm --variant block --backend cuda \
  --architecture sm_89 --iterations 0 --verify-rmsnorm
```

On the Mac, use `--variant block` with the mock CLI to inspect the chosen
source in JSON history. For actual CUDA compilation, compare `rmsnorm.*` and
`rmsnorm-block.*` in the **cuda-sm_89** CI artifact.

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

The GPU-free Linux job uses NVIDIA CUDA 13.0.2 to compile RMSNorm and
attention for `sm_89` through the CLI. It also compiles the trusted checker
separately and assembles the emitted PTX with verbose `ptxas` diagnostics.
Open a CI run and download **cuda-sm_89** under Artifacts within 14 days.
The archive includes the compiler version, JSON histories, PTX, cubins and
logs. Inspect `*.ptxas.log` for reported registers, shared memory and spills.
An omitted field is unknown. Compilation supplies no correctness or timing score.

The [RMSNorm simulation workflow](https://github.com/lmontigny/kevolve/actions/workflows/simulation.yml)
checks Ada and B300 cubins and Rubin PTX on CPU runners. The
[simulator comparison](docs/gpu-simulators.md) explains the controls,
the Rubin machine-code failure and the limits of these results.

CodeQL scans Python, C/C++ and GitHub Actions for security issues. Review
numerical correctness and CUDA changes separately using the
[review checklist](.github/pull_request_template.md). Where GitHub Copilot
review is available, request it with `gh pr edit <number> --add-reviewer @copilot`.

## Project tracking and research

Edit [status.json](status.json) when progress changes. Run
`python3 scripts/project_status.py` and commit the updated [dashboard](STATUS.md).
CI checks for drift and builds the [website](website/) from the same data.
Passing builds on `main` publish to GitHub Pages.

See [PROJECT.md](PROJECT.md),
[the compiler-level and benchmark note](docs/compiler-levels-and-benchmarks.md),
[the kernel optimization research landscape](docs/kernel-optimization-landscape.md),
[the GPU-free evaluation note](docs/gpu-free-evaluation.md),
and [the attention design note](docs/attention-landscape.md) for details.

## License

Apache License 2.0. See [LICENSE](LICENSE).
