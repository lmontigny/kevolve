# GPU-free RMSNorm experiments

Reviewed 2026-12-29. The question for this experiment is whether a simulated
CUDA driver can run kevolve's [fixed checker](../src/kevolve/harness/verify.cu)
and distinguish the serial [baseline](../kernels/rmsnorm/candidate.cu) from a
[no-op kernel](../tests/fixtures/rmsnorm_noop.cu) with the same signature.

## Results on GitHub-hosted Linux CPUs

| PantheonSim profile | Target | Module | Baseline | No-op | Evidence |
| --- | --- | --- | --- | --- | --- |
| [RTX 4090](https://pantheonsim.com/gpus/nvidia-rtx4090/) | `sm_89` | cubin | Pass | Rejected | [Ada run](https://github.com/lmontigny/kevolve/actions/runs/52415514883/job/162137936849) |
| [B300](https://pantheonsim.com/gpus/nvidia-b300/) | `sm_103` | cubin | Pass | Rejected | [Blackwell Ultra run](https://github.com/lmontigny/kevolve/actions/runs/52415514883/job/162137937275) |
| [VR200](https://pantheonsim.com/gpus/nvidia-vr200/) | `sm_107` | PTX | Pass | Rejected | [Rubin PTX run](https://github.com/lmontigny/kevolve/actions/runs/52415657248/job/162138422832) |
| VR200 | `sm_107` | cubin | Invalid read | Unreached | [Default compilation](https://github.com/lmontigny/kevolve/actions/runs/52415514883/job/162137937349) |
| VR200 | `sm_107` | cubin with `ptxas -O0` | Invalid read | Unreached | [Unoptimized compilation](https://github.com/lmontigny/kevolve/actions/runs/52415657248/job/162138422358) |

Each pass covers the [five fixed shapes and tolerances](../kernels/rmsnorm/harness/README.md).
The checker initializes outputs to NaN. The no-op leaves the first element
unwritten, so the checker must return its numerical mismatch code (2).
A driver error, timeout or successful no-op fails the test.

On Rubin, the simulator reported an out-of-allocation `LDG.E` read in warp 0,
lane 0 at instruction offset `0xa80` with default optimization and `0x13a0`
with optimization disabled. Both runs returned CUDA error 700 at synchronization.
The PTX interpreter passed the same inputs. This isolates a difference between
the two execution paths. It does not establish the cause or predict physical
Rubin behavior. A useful follow-up is a minimal reproducer for the memory load
and a comparison with a newer simulator release.

## Reproduce

Open [RMSNorm simulation](https://github.com/lmontigny/kevolve/actions/workflows/simulation.yml),
choose **Run workflow** on `main`, and select the Rubin format. The default
`ptx` exercises all three passing configurations. Select `cubin` or `cubin-O0`
to retry the two known Rubin failures. These modes deliberately surface errors.
Changes to the baseline, host harness, controls or simulation scripts also
trigger the default checks on pull requests.

The [workflow](../.github/workflows/simulation.yml) uses Ubuntu 24.04 x86-64,
[NVIDIA CUDA 13.4.3](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json)
and [PantheonSim 0.2.3](https://github.com/pantheongpu/pantheonsim/releases/tag/v0.2.3)
with its CUDA 13.0 driver shim. Downloads are checksum-pinned. The
[probe](../.github/scripts/simulate-rmsnorm.sh) compiles the trusted host
separately and uses the driver shim only for checker execution. The checker
always reads the same filename. The Rubin PTX job supplies PTX bytes there
and does not test the native binary path.

## What the profiles establish

- The [B300 profile](https://github.com/pantheongpu/pantheonsim/blob/v0.2.3/nvidia/profiles/b300.yaml)
  models [compute capability 10.3](https://developer.nvidia.com/cuda/gpus).
  The [Rubin profile](https://github.com/pantheongpu/pantheonsim/blob/v0.2.3/nvidia/profiles/vr200.yaml)
  includes inferred properties. Both carry `verified: false`.
- The Ada profile shares the RTX 4070 Super's compilation target. These
  checks cover a serial FP32 kernel. They provide no evidence about tensor
  cores, FlashAttention scheduling or hardware latency.
- Simulation produces no kevolve score, hardware history or population entry.
  Real CUDA verification and event timing remain necessary on the target GPU.

## Other tools worth comparing

| Tool | Useful question | Limit for kevolve |
| --- | --- | --- |
| [PantheonSim](https://github.com/pantheongpu/pantheonsim) | Can the driver load and execute the candidate against fixed inputs? | Functional model without timing. Instruction support varies. |
| [FlashGPU-Sim](https://github.com/FlashGPU-Sim/FlashGPU-Sim) | How might memory traffic and scheduling affect simulated cycles? | Lists H100, H200, B200 and RTX 5090 configurations. A B200 model cannot establish B300 performance. |
| [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) | How do architectural changes affect an existing instruction trace? | Collecting new SASS traces normally needs NVIDIA hardware. |
| [cuda4cpu](https://github.com/javier-cabezas/cuda4cpu) | Can a CPU compiler and debugger catch source-level mistakes? | Uses a different compilation path from the cubin checker. |
| [mvcc](https://github.com/doximity/mvcc) | Can we test a port on Apple silicon through Metal? | Its runtime cannot load the existing NVIDIA cubins. |
