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

from kevolve.models import Candidate, EvaluationResult, EvaluationStatus


class Evaluator(Protocol):
    """Evaluate candidate source against an evaluator-owned fixed harness."""

    def evaluate(self, candidate: Candidate) -> EvaluationResult:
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


class CudaEvaluator:
    """Compile CUDA candidates without claiming correctness or performance.

    This is the first CUDA evaluator slice. A successful compilation receives
    ``COMPILED`` rather than ``SUCCESS`` and has no score, so it cannot enter
    the active population before the fixed correctness and benchmark harness
    is implemented.
    """

    metric = "compilation_only"
    _ARCHITECTURE_PATTERN = re.compile(r"sm_[0-9]{2,3}\Z")

    def __init__(
        self,
        *,
        architecture: str = "sm_89",
        timeout_seconds: float = 60.0,
        nvcc: str | Path | None = None,
        runner: CommandRunner | None = None,
    ) -> None:
        if not self._ARCHITECTURE_PATTERN.fullmatch(architecture):
            raise ValueError("architecture must use the form sm_89")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("CUDA compilation timeout must be positive and finite")
        self._architecture = architecture
        self._timeout_seconds = timeout_seconds
        self._nvcc = str(nvcc) if nvcc is not None else None
        self._runner = runner or subprocess.run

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
                completed = self._runner(
                    command,
                    cwd=build_directory,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_seconds,
                    check=False,
                )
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

        duration = time.monotonic() - started
        feedback = self._feedback(
            reason="compiled" if completed.returncode == 0 else "nvcc_failed",
            command=command,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=duration,
            returncode=completed.returncode,
        )
        if completed.returncode != 0:
            return EvaluationResult(
                candidate_id=candidate.candidate_id,
                status=EvaluationStatus.COMPILE_ERROR,
                score=None,
                metric=self.metric,
                is_mock=False,
                feedback=feedback,
            )
        return EvaluationResult(
            candidate_id=candidate.candidate_id,
            status=EvaluationStatus.COMPILED,
            score=None,
            metric=self.metric,
            is_mock=False,
            feedback=feedback,
        )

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
    ) -> dict[str, str | int | float | None | list[str]]:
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
