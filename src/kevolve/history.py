"""Versioned, durable JSON experiment history."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any

from kevolve.models import Candidate, EvaluatedCandidate, EvaluationResult, JsonValue


HISTORY_VERSION = 2


@dataclass(slots=True)
class AttemptRecord:
    iteration: int
    parent_candidate_id: str | None
    status: str
    candidate: dict[str, JsonValue] | None = None
    evaluation: dict[str, JsonValue] | None = None
    error: str | None = None


@dataclass(slots=True)
class RunHistory:
    run_id: str
    workload: str
    config: dict[str, JsonValue]
    environment: dict[str, JsonValue] = field(default_factory=dict)
    version: int = HISTORY_VERSION
    attempts: list[AttemptRecord] = field(default_factory=list)
    final_population: list[dict[str, JsonValue]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "run_id": self.run_id,
            "workload": self.workload,
            "config": self.config,
            "environment": self.environment,
            "attempts": [asdict(attempt) for attempt in self.attempts],
            "final_population": self.final_population,
        }


class JsonHistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, history: RunHistory) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(history.to_dict(), indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


def evaluated_attempt(
    iteration: int,
    candidate: Candidate,
    result: EvaluationResult,
) -> AttemptRecord:
    return AttemptRecord(
        iteration=iteration,
        parent_candidate_id=candidate.parent_id,
        status=result.status.value,
        candidate=candidate.to_dict(),
        evaluation=result.to_dict(),
    )


def population_snapshot(
    entries: list[EvaluatedCandidate],
) -> list[dict[str, JsonValue]]:
    return [entry.to_dict() for entry in entries]
