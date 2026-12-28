"""Backend-independent domain models used by kevolve."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import math
from typing import Any, Mapping


JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


class EvaluationStatus(str, Enum):
    SUCCESS = "success"
    COMPILED = "compiled"
    VERIFIED = "verified"
    COMPILE_ERROR = "compile_error"
    INCORRECT = "incorrect"
    RUNTIME_ERROR = "runtime_error"


@dataclass(frozen=True, slots=True)
class Candidate:
    """A source-only candidate; fixed harness files are never part of this model."""

    candidate_id: str
    source: str
    parent_id: str | None = None
    generation: int = 0

    @classmethod
    def from_source(
        cls,
        source: str,
        *,
        parent_id: str | None = None,
        generation: int = 0,
    ) -> "Candidate":
        if not source.strip():
            raise ValueError("candidate source must not be empty")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        return cls(
            candidate_id=digest,
            source=source,
            parent_id=parent_id,
            generation=generation,
        )

    def to_dict(self) -> dict[str, JsonValue]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    candidate_id: str
    status: EvaluationStatus
    score: float | None
    metric: str
    is_mock: bool
    feedback: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is EvaluationStatus.SUCCESS and self.score is None:
            raise ValueError("successful evaluations require a score")
        if self.status is not EvaluationStatus.SUCCESS and self.score is not None:
            raise ValueError("failed evaluations must not have a score")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("evaluation scores must be finite")
        if not self.metric:
            raise ValueError("evaluation metric must not be empty")

    @property
    def successful(self) -> bool:
        return self.status is EvaluationStatus.SUCCESS

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status.value,
            "score": self.score,
            "metric": self.metric,
            "is_mock": self.is_mock,
            "feedback": dict(self.feedback),
        }


@dataclass(frozen=True, slots=True)
class EvaluatedCandidate:
    candidate: Candidate
    result: EvaluationResult

    def __post_init__(self) -> None:
        if not self.result.successful:
            raise ValueError("population entries must be successful")
        if self.result.candidate_id != self.candidate.candidate_id:
            raise ValueError("candidate and evaluation identifiers do not match")

    @property
    def score(self) -> float:
        assert self.result.score is not None
        return self.result.score

    def to_dict(self) -> dict[str, JsonValue]:
        return {"candidate": self.candidate.to_dict(), "result": self.result.to_dict()}
