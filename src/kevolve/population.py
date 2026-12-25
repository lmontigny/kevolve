"""Bounded selection of successful candidates."""

from __future__ import annotations

from collections.abc import Iterator

from kevolve.models import EvaluatedCandidate


MAX_POPULATION = 5


class Population:
    def __init__(self, capacity: int) -> None:
        if not 1 <= capacity <= MAX_POPULATION:
            raise ValueError(f"population must be between 1 and {MAX_POPULATION}")
        self.capacity = capacity
        self._entries: list[EvaluatedCandidate] = []

    def add(self, entry: EvaluatedCandidate) -> None:
        by_id = {item.candidate.candidate_id: item for item in self._entries}
        by_id[entry.candidate.candidate_id] = entry
        self._entries = sorted(
            by_id.values(),
            key=lambda item: (item.score, item.candidate.candidate_id),
        )[: self.capacity]

    @property
    def best(self) -> EvaluatedCandidate:
        if not self._entries:
            raise LookupError("population is empty")
        return self._entries[0]

    def parent_for_iteration(self, iteration: int) -> EvaluatedCandidate:
        if not self._entries:
            raise LookupError("population is empty")
        return self._entries[(iteration - 1) % len(self._entries)]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[EvaluatedCandidate]:
        return iter(self._entries)
