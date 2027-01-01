"""Evaluation interfaces and evaluator implementations."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from kevolve.benchmark import DEFAULT_SHAPE, benchmark_flag, parse_rmsnorm_timing
from kevolve.environment import ProbeResult, file_digests, run_probe
from kevolve.models import Candidate, EvaluationResult, EvaluationStatus, JsonValue
from kevolve.ptxas import parse_resource_usage


class Evaluator(Protocol):
    """Evaluate candidate source against an evaluator-owned fixed harness."""

    def evaluate(self, candidate: Candidate) -> EvaluationResult:
        ...

    def environment(self) -> dict[str, JsonValue]:
        """Describe the backend, tools and fixed files needed to interpret results."""
        ...


class MockEvaluator:
    """Stable synthetic evaluation for development without CUDA.

    The numeric score is an arbitrary mock cost unit where lower is better. It
    is intentionally not a duration and must never be presented as one.
    """

    metric = "mock_cost_units"
    _FAILURE_MARKERS = (
        ("KEVOLVE_MOCK_COMPILE_ERROR", EvaluationStatus.COMPILE_ERROR),
        ("KEVOLVE_MOCK_INCORRECT", EvaluationStatus.INCORRECT),
        ("KEVOLVE_MOCK_RUNTIME_ERROR", EvaluationStatus.RUNTIME_ERROR),
    )

    def __init__(self, *, seed: int = 0) -> None:
        self._seed = seed

    def environment(self) -> dict[str, JsonValue]:
        return {
            "backend": "mock",
            "seed": self._seed,
            "note": "synthetic scores; no compiler or GPU is involved",
        }

    def evaluate(self, candidate: Candidate) -> EvaluationResult:
        for marker, status in self._FAILURE_MARKERS:
            if marker in candidate.source:
                return EvaluationResult(
                    candidate_id=candidate.candidate_id,
                    status=status,
                    score=None,
                    metric=self.metric,
                    is_mock=True,
                    feedback={"reason": f"synthetic failure requested by {marker}"},
                )

        payload = f"{self._seed}\0{candidate.source}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        score = round(1.0 + (value % 900_000) / 10_000, 4)
        return EvaluationResult(
            candidate_id=candidate.candidate_id,
            status=EvaluationStatus.SUCCESS,
            score=score,
            metric=self.metric,
            is_mock=True,
            feedback={
                "note": "deterministic synthetic score; not a GPU measurement",
                "seed": self._seed,
            },
        )


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
Probe = Callable[[list[str]], ProbeResult]

_HARNESS = Path(__file__).resolve().parent / "harness"
_GPU_QUERY = "name,driver_version,compute_cap,memory.total"


class CudaEvaluator:
    """Only verified RMSNorm kernels with valid CUDA event timings earn a score."""

    _ARCHITECTURE_PATTERN = re.compile(r"sm_[0-9]{2,3}\Z")

    def __init__(
        self,
        *,
        architecture: str = "sm_89",
        verify_rmsnorm: bool = False,
        benchmark_rmsnorm: bool = False,
        benchmark_shape: tuple[int, int] = DEFAULT_SHAPE,
        seed: int = 0,
        timeout_seconds: float = 60.0,
        nvcc: str | Path | None = None,
        runner: CommandRunner | None = None,
        probe: Probe | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        if not self._ARCHITECTURE_PATTERN.fullmatch(architecture):
            raise ValueError("architecture must use the form sm_89")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("CUDA compilation timeout must be positive and finite")
        self._architecture = architecture
        self._verify_rmsnorm = verify_rmsnorm or benchmark_rmsnorm
        if not benchmark_rmsnorm and benchmark_shape != DEFAULT_SHAPE:
            raise ValueError("benchmark_shape requires benchmark_rmsnorm")
        self._benchmark_flag = benchmark_flag(benchmark_shape) if benchmark_rmsnorm else None
        self._benchmark_shape = benchmark_shape
        self._benchmark_rmsnorm = benchmark_rmsnorm
        self._seed = seed
        self.metric = "rmsnorm_correctness" if verify_rmsnorm else "compilation_only"
        if benchmark_rmsnorm:
            self.metric = "rmsnorm_median_ms"
        self._timeout_seconds = timeout_seconds
        self._nvcc = str(nvcc) if nvcc is not None else None
        self._runner = runner or subprocess.run
        self._probe = probe or run_probe
        # Optional raw compiler output, keyed by the stable candidate ID.
        self._artifact_dir = artifact_dir

    def environment(self) -> dict[str, JsonValue]:
        """Record compiler, driver and GPU details. Probe failures are data."""
        nvcc = self._nvcc or shutil.which("nvcc")
        description: dict[str, JsonValue] = {
            "backend": "cuda",
            "architecture": self._architecture,
            "verify_rmsnorm": self._verify_rmsnorm,
            "benchmark_rmsnorm": self._benchmark_rmsnorm,
            "timeout_seconds": self._timeout_seconds,
            "nvcc": (
                self._probe([nvcc, "--version"])
                if nvcc
                else {"tool": "nvcc", "available": False}
            ),
            "gpus": self._probe(
                ["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader"]
            ),
        }
        if self._benchmark_rmsnorm:
            description["benchmark_shape"] = list(self._benchmark_shape)
        if self._verify_rmsnorm:
            description["harness_sha256"] = file_digests(
                {name: _HARNESS / name for name in ("rmsnorm.hpp", "verify.cu")}
            )
        description["nvcc_release"] = _nvcc_release(description["nvcc"])
        description["gpu_list"] = _gpu_list(description["gpus"])
        return description

    def evaluate(self, candidate: Candidate) -> EvaluationResult:
        nvcc = self._nvcc or shutil.which("nvcc")
        if nvcc is None:
            return self._failure(
                candidate,
                reason="nvcc_not_found",
                stderr="nvcc was not found on PATH",
            )

        command = [
            nvcc,
            "--std=c++17",
            f"--gpu-architecture={self._architecture}",
            "--cubin",
            "--resource-usage",
            "candidate.cu",
            "--output-file",
            "candidate.cubin",
        ]
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="kevolve-nvcc-") as directory:
                build_directory = Path(directory)
                (build_directory / "candidate.cu").write_text(
                    candidate.source,
                    encoding="utf-8",
                )
                completed = self._run(command, build_directory)
                compiled = completed.returncode == 0
                feedback = self._feedback(
                    reason="compiled" if compiled else "nvcc_failed",
                    command=command,
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                    duration_seconds=time.monotonic() - started,
                    returncode=completed.returncode,
                )
                feedback["resources"] = parse_resource_usage(completed.stderr)
                if self._artifact_dir is not None:
                    feedback["artifacts"] = self._save_artifacts(
                        nvcc, candidate, build_directory, completed, compiled
                    )
                if not compiled:
                    status = EvaluationStatus.COMPILE_ERROR
                elif self._verify_rmsnorm:
                    status = self._verify(
                        nvcc, build_directory, feedback, self._held_out_seed(candidate)
                    )
                else:
                    status = EvaluationStatus.COMPILED
        except subprocess.TimeoutExpired as exc:
            return self._failure(
                candidate,
                reason="compile_timeout",
                command=command,
                stdout=self._text(exc.stdout),
                stderr=self._text(exc.stderr),
                duration_seconds=time.monotonic() - started,
            )
        except OSError as exc:
            return self._failure(
                candidate,
                reason="compiler_execution_error",
                command=command,
                stderr=f"{type(exc).__name__}: {exc}",
                duration_seconds=time.monotonic() - started,
            )

        score = None
        if status is EvaluationStatus.SUCCESS:
            timing = feedback["timing"]
            assert isinstance(timing, dict)
            score = float(timing["median_ms"])
        return EvaluationResult(
            candidate_id=candidate.candidate_id,
            status=status,
            score=score,
            metric=self.metric,
            is_mock=False,
            feedback=feedback,
        )

    def _run(self, command: list[str], directory: Path) -> subprocess.CompletedProcess[str]:
        return self._runner(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=self._timeout_seconds,
            check=False,
        )

    def _save_artifacts(
        self,
        nvcc: str,
        candidate: Candidate,
        directory: Path,
        compiled: subprocess.CompletedProcess[str],
        succeeded: bool,
    ) -> dict[str, JsonValue]:
        """Write the compiler log and, after a successful build, the PTX."""
        assert self._artifact_dir is not None
        self._artifact_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{candidate.candidate_id}.{self._architecture}"
        log = self._artifact_dir / f"{stem}.compiler.txt"
        log.write_text(compiled.stdout + compiled.stderr, encoding="utf-8")
        saved: dict[str, JsonValue] = {"compiler_log": log.name}
        if not succeeded:
            return saved
        command = [
            nvcc, "--std=c++17", f"--gpu-architecture={self._architecture}",
            "--ptx", "candidate.cu", "--output-file", "candidate.ptx",
        ]
        try:
            result = self._run(command, directory)
        except (OSError, subprocess.TimeoutExpired) as exc:
            saved["ptx_error"] = type(exc).__name__
            return saved
        ptx = directory / "candidate.ptx"
        if result.returncode != 0 or not ptx.is_file():
            saved["ptx_error"] = f"nvcc --ptx exited with {result.returncode}"
            return saved
        data = ptx.read_bytes()
        target = self._artifact_dir / f"{stem}.ptx"
        target.write_bytes(data)
        saved["ptx"] = target.name
        saved["ptx_sha256"] = hashlib.sha256(data).hexdigest()
        return saved

    def _held_out_seed(self, candidate: Candidate) -> int:
        # Stable for a run seed and candidate, but absent from candidate source.
        payload = f"rmsnorm-held-out\0{self._seed}\0{candidate.source}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")

    def _verify(
        self,
        nvcc: str,
        directory: Path,
        feedback: dict[str, JsonValue],
        held_out_seed: int,
    ) -> EvaluationStatus:
        # Only the installed package supplies host code. The workload supplies
        # device code via candidate.cubin, never a harness path or a host object.
        harness = _HARNESS / "verify.cu"
        build = [nvcc, "--std=c++17", str(harness), "-lcuda", "-o", "verify"]
        stage = "harness_build"
        try:
            compiler = self._run(build, directory)
            feedback[stage] = self._diagnostics(compiler)
            if compiler.returncode != 0:
                return EvaluationStatus.RUNTIME_ERROR

            stage = "harness_run"
            feedback["correctness"] = "error"
            feedback["held_out_seed"] = str(held_out_seed)
            command = ["./verify", str(held_out_seed)]
            if self._benchmark_flag:
                command.append(self._benchmark_flag)
            result = self._run(command, directory)
            feedback[stage] = self._diagnostics(result)
        except subprocess.TimeoutExpired as exc:
            feedback[stage] = {
                "error": "timeout",
                "stdout": self._text(exc.stdout),
                "stderr": self._text(exc.stderr),
            }
            return EvaluationStatus.RUNTIME_ERROR
        except OSError as exc:
            feedback[stage] = {"error": str(exc)}
            return EvaluationStatus.RUNTIME_ERROR

        if result.returncode == 2:
            feedback["correctness"] = "failed"
            return EvaluationStatus.INCORRECT
        if result.returncode == 0 and self._benchmark_rmsnorm:
            try:
                feedback["timing"] = parse_rmsnorm_timing(
                    result.stdout, self._architecture, self._benchmark_shape,
                )
            except (ValueError, OverflowError) as exc:
                feedback["benchmark"] = "error"
                feedback["timing_error"] = str(exc)
                return EvaluationStatus.RUNTIME_ERROR
            feedback["correctness"] = "passed"
            feedback["benchmark"] = "measured"
            return EvaluationStatus.SUCCESS
        if result.returncode == 0 and result.stdout.strip() == "RMSNorm verified":
            feedback["correctness"] = "passed"
            return EvaluationStatus.VERIFIED
        return EvaluationStatus.RUNTIME_ERROR

    @staticmethod
    def _diagnostics(result: subprocess.CompletedProcess[str]) -> dict[str, JsonValue]:
        return {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    def _failure(
        self,
        candidate: Candidate,
        *,
        reason: str,
        command: Sequence[str] = (),
        stdout: str = "",
        stderr: str = "",
        duration_seconds: float = 0.0,
    ) -> EvaluationResult:
        return EvaluationResult(
            candidate_id=candidate.candidate_id,
            status=EvaluationStatus.COMPILE_ERROR,
            score=None,
            metric=self.metric,
            is_mock=False,
            feedback=self._feedback(
                reason=reason,
                command=command,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration_seconds,
                returncode=None,
            ),
        )

    def _feedback(
        self,
        *,
        reason: str,
        command: Sequence[str],
        stdout: str,
        stderr: str,
        duration_seconds: float,
        returncode: int | None,
    ) -> dict[str, JsonValue]:
        return {
            "architecture": self._architecture,
            "command": list(command),
            "compilation": reason,
            "correctness": "not_run",
            "benchmark": "not_run",
            "duration_seconds": round(duration_seconds, 6),
            "returncode": returncode,
            "stdout": stdout,
            "stderr": stderr,
        }

    @staticmethod
    def _text(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value


def _nvcc_release(probe: JsonValue) -> str | None:
    """Extract e.g. "13.4, V13.4.92" from `nvcc --version` output."""
    if not isinstance(probe, dict) or probe.get("returncode") != 0:
        return None
    match = re.search(r"release ([^\n]+)", str(probe.get("stdout", "")))
    return match.group(1).strip() if match else None


def _gpu_list(probe: JsonValue) -> list[JsonValue]:
    """Parse `nvidia-smi --query-gpu` CSV rows. Empty when no GPU is visible."""
    if not isinstance(probe, dict) or probe.get("returncode") != 0:
        return []
    keys = _GPU_QUERY.split(",")
    gpus: list[JsonValue] = []
    for line in str(probe.get("stdout", "")).splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == len(keys):
            gpus.append(dict(zip(keys, values)))
    return gpus
