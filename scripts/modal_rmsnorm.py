"""Opt-in, single-GPU RMSNorm experiment. Run with the Modal CLI."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

import modal


app = modal.App("kevolve-rmsnorm")
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu22.04"
# Modal may substitute H200 for H100 without the exact-model suffix.
TARGETS = {"T4": ("T4", "7.5"), "H100": ("H100!", "9.0"), "B200": ("B200", "10.0")}


def architecture(gpu: str, info: str) -> str:
    """Reject substitutions, including GPUs that share a compute capability."""
    rows = info.splitlines()
    fields = [part.strip() for part in rows[0].split(",")] if len(rows) == 1 else []
    capability = TARGETS[gpu][1]
    if (len(fields) != 4 or fields[1] != capability
            or not re.search(rf"\b{gpu}\b", fields[0], re.IGNORECASE)):
        raise RuntimeError(f"Expected one {gpu} with compute capability {capability}, got {info}")
    return "sm_" + capability.replace(".", "")


def with_sources(image: modal.Image) -> modal.Image:
    if not modal.is_local():
        return image
    root = Path(__file__).resolve().parents[1]
    for relative in (
        *(path.relative_to(root) for path in sorted((root / "src/kevolve").glob("*.py"))),
        Path("src/kevolve/harness/verify.cu"),
        Path("src/kevolve/harness/rmsnorm.hpp"),
        Path("kernels/rmsnorm/candidate.cu"),
        Path("kernels/rmsnorm/variants/block.cu"),
        Path("kernels/rmsnorm/variants/vector.cu"),
        Path("tests/fixtures/rmsnorm_noop.cu"),
    ):
        image = image.add_local_file(root / relative, remote_path=f"/work/{relative}")
    return image


def gpu_environment(gpu: str) -> dict:
    info = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total",
        "--format=csv,noheader",
    ], text=True).strip()
    print(info)
    arch = architecture(gpu, info)
    return {
        "version": 1, "image": IMAGE, "gpu": info,
        "requested_gpu": gpu, "architecture": arch,
        "nvcc": subprocess.check_output(["nvcc", "--version"], text=True).strip(),
    }


image = with_sources(modal.Image.from_registry(IMAGE, add_python="3.12"))


@app.function(image=image, gpu="T4", timeout=180, retries=0, max_containers=1)
def experiment(gpu: str, iterations: int, seed: int, verify_only: bool) -> dict:
    import os

    result = gpu_environment(gpu)
    arch = result["architecture"]
    with tempfile.TemporaryDirectory() as tmp:
        control = Path(tmp) / "rmsnorm"
        control.mkdir()
        noop = Path("/work/tests/fixtures/rmsnorm_noop.cu")
        (control / "candidate.cu").write_bytes(noop.read_bytes())
        for name, workload, count in (
            ("control", control, 0),
            ("search", Path("/work/kernels/rmsnorm"), iterations),
        ):
            history = Path(tmp) / f"{name}.json"
            command = [
                sys.executable, "-m", "kevolve", "optimize", str(workload),
                "--backend", "cuda", "--architecture", arch,
                "--iterations", str(count), "--seed", str(seed),
                "--verify-rmsnorm" if verify_only else "--benchmark-rmsnorm",
                "--history", str(history),
            ]
            if name == "search":
                command.extend(["--generator", "rmsnorm"])
            process = subprocess.run(
                command, cwd=tmp, env={**os.environ, "PYTHONPATH": "/work/src"},
                capture_output=True, text=True,
            )
            if name == "control":
                print("No-op control (numerical failure expected)")
            print(process.stdout, process.stderr)
            data = json.loads(history.read_text()) if history.is_file() else None
            result[name] = {
                "exit_code": process.returncode, "history": data,
                "stdout": process.stdout, "stderr": process.stderr,
            }
            if data is None:
                break
            if name == "control":
                attempt = data["attempts"][0]
                evaluation = attempt["evaluation"]
                if (process.returncode != 1 or attempt["status"] != "incorrect"
                        or evaluation["score"] is not None or data["final_population"]
                        or evaluation["feedback"]["benchmark"] != "not_run"):
                    break
                print("No-op rejected without a timing score. Starting search.")
    return result


@app.local_entrypoint()
def main(gpu: str = "T4", iterations: int = 3, seed: int = 0, verify_only: bool = False) -> None:
    gpu = gpu.upper()
    if gpu not in TARGETS:
        raise ValueError(f"gpu must be one of {', '.join(TARGETS)}")
    if not 0 <= iterations <= 32:
        raise ValueError("iterations must be between 0 and 32")
    worker = experiment.with_options(gpu=TARGETS[gpu][0])
    result = worker.remote(gpu, iterations, seed, verify_only)
    path = Path(".kevolve/modal") / f"{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    if "search" not in result or result["search"]["exit_code"] != 0:
        raise RuntimeError(f"RMSNorm experiment failed. Inspect {path}")
