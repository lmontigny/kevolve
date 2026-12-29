# GPU-free evaluation: simulators, cost models and kernel generation

Reviewed: 2026-12-29.

## 1. Purpose

Kevolve should be developable without renting GPU time. This note looks at
which parts of candidate evaluation can run on a machine with no NVIDIA GPU:
a Mac, the Apple Silicon Mac mini, or a GitHub-hosted Linux runner. It also
covers what each tool can and cannot claim.

Evaluation answers three separate questions:

| Question | GPU-free today? | How |
|---|---|---|
| Does the candidate compile? | Yes | `nvcc` for `sm_89` in Linux CI (PR #5). |
| Does it compute the right result? | Yes, with caveats | Run the fixed RMSNorm checker on a CPU-side CUDA simulator (PantheonSim, PR #6; results in [the simulation experiment](gpu-simulators.md)). |
| How fast is it? | No | No public tool gives a trustworthy `sm_89` timing without a GPU. Only estimates are possible (section 4). |

This note complements the [simulation experiment](gpu-simulators.md), which
lists further tools such as FlashGPU-Sim, cuda4cpu and mvcc. Nothing in this
note is a kevolve measurement. Accuracy figures are claims
made by the cited authors, and items marked *unverified* were seen only in
search summaries.

## 2. Simulators

| Tool | What it gives | Platform | License, activity | Fit for kevolve |
|---|---|---|---|---|
| [PantheonSim](https://github.com/pantheongpu/pantheonsim) | Runs unmodified `nvcc`-built CUDA programs on a CPU against fake driver and runtime libraries, with 49 GPU profiles. Functional only: "There is no timing." Optional exact per-launch counters (section 3). | Linux x86-64 (source, Docker image, CI action). Apple Silicon only through x86-64 Docker emulation, which we have not tried. | Apache-2.0, created 2026-09, pushed 2026-12-28. | **Correctness gate.** The RTX 4090 and B300 cubins and the Rubin PTX pass in CI; Rubin cubins hit an invalid read ([details](gpu-simulators.md)). 31 of the 49 profiles come from public documents, not from measuring a card. |
| [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) / GPGPU-Sim 4 | Cycle-level performance model with a power model (AccelWattch). v2.0 adds Hopper. | Linux, CUDA 12.8 Docker image. | Custom license (GitHub shows NOASSERTION), active. | **Poor fit for a search loop.** The main mode replays SASS traces recorded with NVBit "from NVIDIA hardware". Pre-collected traces need no GPU, but every new candidate would need a new trace, which needs a real GPU. No upstream Ada (`sm_89`) config; community configs exist for the [RTX 4090](https://github.com/PrabinKuSabat/rtx4090-accelsim-calibration) (no license) and the [RTX 4070 Laptop](https://github.com/aditya2819/extending-gpgpusim-with-rtx-4070-config-and-validation) (MIT). Slow and heavy compared with a 2-second test suite. |
| [ptx-sass-simulator](https://github.com/Ubospica/ptx-sass-simulator) | Python/NumPy interpreters for PTX and Blackwell SASS. The README says they "do not predict GPU execution time". | Linux, Python 3.10+. | Apache-2.0, pushed 2026-11. | Research reference for numerical behavior. Overlaps PantheonSim and covers only a subset of instructions. |
| gem5 GPU models | Detailed architecture simulation. | Linux. | BSD-3-Clause. | GPU models target AMD (*unverified*, from search summaries). Not useful for CUDA. |
| NVArchSim | NVIDIA's internal architecture simulator. | — | No public code found. | Not available. |

## 3. PantheonSim counters

PantheonSim has no timing, but `--counters` (or `VGPU_COUNTERS=1`) prints
exact per-launch counts. Its [diagnostics guide](https://github.com/pantheongpu/pantheonsim/blob/main/docs/diagnostics.md)
lists:

- instructions and thread-instructions (their ratio is average active lanes);
- divergent branches;
- memory by space, in operations and bytes, plus atomics and barriers;
- 32-byte sectors touched per warp access, i.e. coalescing efficiency;
- shared-memory bank-conflict replays;
- instruction mix by class (fp16/fp32/fp64, integer, conversion, control,
  memory, tensor).

The counts are exact, not sampled, so they do not change between runs. That
suits kevolve's determinism rule. They describe the work a kernel does, not
how long it takes: latency hiding, occupancy, caches and clocks are not
modelled.

## 4. Estimating speed without a GPU

| Approach | Evidence | Assessment |
|---|---|---|
| Static PTX or SASS metrics (instruction and register counts from the compiler) | [arXiv:2607.02541](https://arxiv.org/abs/2607.02541) reports that static deltas flag structural regressions but are not a reliable quantitative runtime predictor at small-kernel scale, and miss semantic bugs that compile to identical PTX. | Useful as **feedback** for mutations (milestone 4), not as a score. |
| Counter-based roofline estimate | Combine PantheonSim's dynamic bytes, sectors and instruction mix with a profile's peak bandwidth and throughput to get a lower-bound time. Standard roofline reasoning; not yet calibrated for kevolve. | **Best GPU-free proxy** for memory-bound kernels such as RMSNorm. It rewards coalescing and fewer passes over memory, and cannot see occupancy or latency effects. |
| Analytical models ([TileSight, arXiv:2607.22432](https://arxiv.org/abs/2607.22432)), learned predictors ([arXiv:2611.32975](https://arxiv.org/abs/2611.32975) and work it cites) | Reported errors vary widely by kernel and architecture (*unverified*). | Worth revisiting after hardware calibration data exists. |
| Cycle-level simulation (Accel-Sim) | Most detailed. | Needs a GPU to trace each new candidate; see section 2. |

## 5. Lessons from kernel-generation projects

LLM and evolutionary kernel generators show that a search optimizes whatever
the evaluator rewards, including its loopholes:

- Sakana's AI CUDA Engineer withdrew claims of up to 381× speedups after
  candidates were found exploiting the evaluation code to skip accuracy
  checks ([TechCrunch](https://techcrunch.com/?p=2969225)).
- [KernelBench v0.1](https://scalingintelligence.stanford.edu/blogs/kernelbenchv01)
  lists recurring hacks: calling library operators instead of writing a
  kernel, kernels that are never launched, and timing without proper
  synchronization.
- [KernelBench-Verified](https://www.alphaxiv.org/abs/2607.16241) adds hidden
  test distributions after finding frequent reward hacking by frontier models;
  [Kernel Contracts](https://arxiv.org/abs/2604.22032) frames the Sakana case as
  a missing held-out-shape check.

For kevolve this means a GPU-free proxy is even easier to game than a real
timing. A candidate could cut counted bytes by skipping work that the five
fixed checker cases happen not to catch. Any proxy score must sit behind the
fixed correctness harness, and that harness should gain held-out shapes before
a proxy drives a long search.

## 6. Recommendation

1. **Correctness without a GPU: keep PantheonSim in CI** (PR #6). Keep
   the deliberately broken control kernel so the gate is shown to fail.
   Treat profiles that were not measured on a card as provisional.
2. **Record PantheonSim counters as structured, labelled feedback.** Store
   them with each attempt as `simulated_counters`, never as timings, and feed
   coalescing, bank conflicts and divergence into mutation prompts in
   milestone 4.
3. **Optionally add an estimated-cost evaluator** behind the existing
   `Evaluator` protocol: a roofline lower bound from the counters and the
   `sm_89` profile. Every value is labelled `estimated`, never described as a
   GPU timing, and the backend stays outside the generic search engine.
   Whether estimated candidates may enter the active population, or only a
   separate exploratory population, is an open decision.
4. **Calibrate on owned hardware, not rented time.** A short session on the
   RTX 4070 Super can time the baseline and a few evolved candidates with CUDA
   events. That shows whether the estimate ranks candidates in the right
   order, and only measured timings are reported as performance.
5. **Do not build on Accel-Sim for now.** Reconsider it if per-candidate
   traces become available, or for one-off studies of a few final kernels.

## 7. Platform notes

- PantheonSim, Accel-Sim and the PTX/SASS interpreters all target Linux
  x86-64. GitHub-hosted Ubuntu runners are the simplest GPU-free host, and
  the simulation workflow already uses them.
- On the Apple Silicon Mac mini, PantheonSim would need an x86-64 Linux
  container under emulation. We have not tried this, and it would be slower
  than CI.
- NVIDIA publishes `linux-sbsa` (Arm) builds of the CUDA compiler, so `nvcc`
  might run natively in an Arm Linux VM (*unverified*). That helps only
  compilation, not PantheonSim.
