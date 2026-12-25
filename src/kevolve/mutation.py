"""Candidate mutation interfaces."""

from __future__ import annotations

from typing import Mapping, Protocol

from kevolve.models import Candidate, JsonValue


class MutationGenerator(Protocol):
    def generate(
        self,
        parent: Candidate,
        *,
        iteration: int,
        feedback: Mapping[str, JsonValue],
    ) -> str:
        """Return candidate source only, never harness content or filesystem edits."""
        ...


class DeterministicMutationGenerator:
    """Local generator that makes reproducible, semantics-neutral mutations."""

    def __init__(self, *, seed: int = 0) -> None:
        self._seed = seed

    def generate(
        self,
        parent: Candidate,
        *,
        iteration: int,
        feedback: Mapping[str, JsonValue],
    ) -> str:
        del feedback
        return (
            parent.source.rstrip()
            + "\n"
            + f"// kevolve deterministic mutation seed={self._seed} iteration={iteration}\n"
        )
