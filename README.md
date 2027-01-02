# kevolve

`kevolve` is a lightweight, open-source educational experiment in evolutionary
GPU kernel optimization. Its goal is to understand how kernel transformations,
compiler output, and hardware performance relate, not to build a commercial
product or service.

It keeps candidate generation, evaluation, population selection, and experiment
history separate so each part can be replaced independently.

**[Project plan and next steps](PLAN.md)** ·
[Results](STATUS.md) ·
[Issues and PRs](https://github.com/lmontigny/kevolve/issues/15) ·
[Website](https://www.lmontigny.com/kevolve/)

## Try it locally

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
kevolve optimize kernels/rmsnorm --generator rmsnorm --iterations 6
```

### Generate real CUDA mutations

This runs the [RMSNorm generator](src/kevolve/rmsnorm.py) locally and scores
the resulting CUDA source with the deterministic **mock** evaluator. You can
inspect each candidate in the JSON history without CUDA or a model. The
default `smoke` generator still only adds comments for plumbing tests.

The first seeded proposal replaces the [serial baseline](kernels/rmsnorm/candidate.cu)
with the [block kernel](kernels/rmsnorm/variants/block.cu). Later proposals
prefer untried configurations with fewer changes from their parent. The
generator varies active warps (1, 2, 4 or 8), independent FP32 accumulators
per thread (1, 2, 4 or 8) and shuffle type (down or XOR). All 32 combinations
keep the 256-thread launch fixed. Starting from `--variant block` leaves 31
other combinations. Use `--seed` to change deterministic tie breaking.

With `nvcc`, compile the entire set and record the source, parent IDs and
diagnostics in one history file.

```bash
kevolve optimize kernels/rmsnorm --generator rmsnorm --iterations 32 \
  --backend cuda --architecture sm_89 --history .kevolve/screen.json
```

Every CUDA compilation records `ptxas` resource usage per kernel in
`feedback.resources`: registers, shared memory, stack frame, spill stores and
loads, and barriers. Fields an older `nvcc` does not report stay `null`.
Model prompts receive a one-line summary of these values only. Add
`--artifacts DIR` to also save the compiler log and PTX for each candidate,
named by candidate ID and architecture.

On the target GPU, add `--verify-rmsnorm` to require the fixed checker to
pass before using a child as the next parent. Without it, the only gate is
compilation. Failed mutations consume an attempt and leave the previous
parent in place. A failed baseline stops the run. Any failure in the sweep
returns a nonzero exit code. Untimed CUDA results have no score and cannot
enter the ranked population.

The [GPU-free simulation run](https://github.com/lmontigny/kevolve/actions/runs/52507586655)
checked all 32 generated kernels plus the serial baseline on each profile.
Download **rmsnorm-screen** artifacts from the
[workflow](https://github.com/lmontigny/kevolve/actions/workflows/simulation.yml)
within 14 days for the generated `.cu` files, compile-only history and
separate simulator logs. These checks establish no GPU speedup.

### Optional model guidance

If you already run Ollama with a local model, add `--ollama-model MODEL_NAME`
to either generator command above. Each iteration sends the parent source,
evaluation feedback and remaining choices to the
[Ollama API](https://docs.ollama.com/api/generate) on `127.0.0.1:11434`.
Only use a service and model you trust with those inputs. The CLI uses an
installed model. The [selector](src/kevolve/ollama.py) accepts a single
integer choice in JSON for `--generator rmsnorm`. Only constants from the
fixed search space can enter that template. Invalid replies and timeouts appear as `mutation_error` in
history.

The [paired H100 experiment](docs/paired-search.md) gives the seeded policy
and Qwen2.5-Coder the same parallel starting kernel and four proposals per
seed. New comparisons use a [shared seeded order](docs/feedback-search.md#balanced-proposal-order)
with distinct first choices across the study seeds. Use `--legacy-order` to
replay the original ordering. The Modal image downloads the pinned model and runs Ollama
on the worker CPU. The second command uses one billable H100.

```sh
modal run -m scripts.modal_compare --prepare-only
modal run --detach -m scripts.modal_compare
```

### How does CUDA compare with PyTorch?

The [library benchmark](docs/rmsnorm-baselines.md) measures weighted FP32
RMSNorm against eager PyTorch and `torch.compile` on H100 and B200.
It compares four-proposal choices with a full CUDA sweep on the same
measurements. All paths use CUDA graph replay. Keep these numbers separate
from direct launches. The dependencies are confined to the optional Modal
image.

The [B200 and H100 profiling study](docs/rmsnorm-profile.md) compares
pointer aliasing, block size, width specialization and vector reuse.
On B200 at 1,024 × 4,096, adding `__restrict__` to the block kernel
reduced median latency from 6.629 to 5.853 µs. Compiled PyTorch reached
5.739 µs. This comparison assumes disjoint buffers.

### Does compiler feedback help?

The [three-way experiment](docs/feedback-search.md) compares seeded search,
Qwen with timing alone and Qwen with timing plus compiler resource usage.
All start from the same parallel RMSNorm kernel. The second search space
uses [vectorized CUDA](kernels/rmsnorm/variants/vector.cu) with tunable
input reuse. Both spaces use the same fixed checker and CUDA-event protocol.

The [H100 and B200 experiment](docs/rmsnorm-transfer.md) repeats the search
with balanced proposal order and tests a fixed pair of kernels on three shapes.
The [research comparison](docs/kernel-optimization-landscape.md#7-where-kevolve-stands)
explains why the original H100 gain supports the vector implementation and
what evidence would establish an advantage for the search policy.

Try all 32 vector configurations locally with synthetic scores.

```sh
kevolve optimize kernels/rmsnorm --generator rmsnorm --variant vector --iterations 31
```

The CLI starts from the default vector kernel and generates the other 31.
Add `--backend cuda --architecture sm_90 --benchmark-rmsnorm` on H100 to
verify and time them. The comparison runner uses the original block kernel
as its common starting point for both search spaces.

### Model-written CUDA expressions

The [source-edit experiment](docs/rmsnorm-source-edits.md) starts from
the four-accumulator XOR kernel. The model writes a per-thread sum. Kevolve
validates its addition tree and reconstructs just that statement. The
first H100 edit passed verification and showed no speedup. The
[compiler comparison](docs/rmsnorm-source-edits.md#compiler-comparison)
shows how the edit shortened the addition chain while using the same
registers and shared memory. Replay it on a CPU-only Modal worker with
`modal run -m scripts.modal_compiler`.

With Ollama running locally, preview a proposal with mock scoring on the Mac.
The history records rejected and duplicate replies. A rejected proposal
makes the CLI exit nonzero, even if the baseline passed.

```sh
kevolve optimize kernels/rmsnorm --generator rmsnorm-edit \
  --ollama-model qwen2.5-coder:1.5b --backend mock --iterations 1
```

For future Python kernels, see [Triton and Helion in the plan](PLAN.md#python-kernel-dsls).
Both frontends are proposals.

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
launch and numerical tolerances. See the [H100 and B200 comparison](docs/modal-h100-b200.md)
and the [Tesla T4 sweep](docs/modal-t4.md).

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

### Rank candidates with CUDA events

On a Linux machine with a physical NVIDIA GPU, set the target to its native
architecture. This example uses an RTX 4070 Super.

```bash
kevolve optimize kernels/rmsnorm --backend cuda --architecture sm_89 \
  --generator rmsnorm --iterations 6 --benchmark-rmsnorm
```

On a Mac with a configured Modal CLI, choose **one** of these commands.
Each uses one billable GPU. No local CUDA installation is needed.

```bash
modal run scripts/modal_rmsnorm.py --gpu T4 --iterations 3
modal run scripts/modal_rmsnorm.py --gpu H100 --iterations 3
modal run scripts/modal_rmsnorm.py --gpu B200 --iterations 3
```

The [runner](scripts/modal_rmsnorm.py) first rejects a no-op, then runs the
same hardware CLI on the selected GPU. T4 remains the default. The runner
uses CUDA 12.8.1, checks the assigned GPU and compiles for `sm_75` (T4),
`sm_90` (H100) or `sm_100` (B200). It requests an exact H100 to prevent
[Modal's automatic H200 upgrade](https://modal.com/docs/guide/gpu).
Results return to `.kevolve/modal/` on your Mac. Add `--verify-only` to
skip timing. Modal is optional and never runs in CI.
The [timing protocol](kernels/rmsnorm/harness/README.md#hardware-timing)
checks correctness before ranking candidates by median kernel time.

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
checks generated variants on Ada and B300 cubins and Rubin PTX on CPU runners. The
[simulator comparison](docs/gpu-simulators.md) explains the controls,
the Rubin machine-code failure and the limits of these results.

CodeQL scans Python, C/C++ and GitHub Actions for security issues. Review
numerical correctness and CUDA changes separately using the
[review checklist](.github/pull_request_template.md). Where GitHub Copilot
review is available, request it with `gh pr edit <number> --add-reviewer @copilot`.

## Project tracking and research

Keep all priorities, milestones and future work in [PLAN.md](PLAN.md).
The [website](website/) reads its stage table directly. Record measured results
and limitations in [status.json](status.json), then run
`python3 scripts/project_status.py` to regenerate [STATUS.md](STATUS.md).
CI checks the plan and the generated report.
Passing builds on `main` publish to GitHub Pages.

See [PROJECT.md](PROJECT.md),
[the compiler-level and benchmark note](docs/compiler-levels-and-benchmarks.md),
[the kernel optimization research landscape](docs/kernel-optimization-landscape.md),
[the GPU-free evaluation note](docs/gpu-free-evaluation.md),
and [the attention design note](docs/attention-landscape.md) for details.

## License

Apache License 2.0. See [LICENSE](LICENSE).
