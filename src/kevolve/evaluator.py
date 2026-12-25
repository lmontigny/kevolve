"""Evaluation interfaces and the deterministic local evaluator."""

from __future__ import annotations

import hashlib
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
