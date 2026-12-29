"""Bounded CUDA mutations for the RMSNorm block kernel."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
from itertools import product
import json
from typing import NamedTuple

from kevolve.models import Candidate, JsonValue


class Tuning(NamedTuple):
    warps: int
    accumulators: int
    butterfly: bool

    def constants(self) -> str:
        return (
            f"constexpr int kWarps = {self.warps};\n"
            f"constexpr int kAccumulators = {self.accumulators};\n"
            f"constexpr bool kButterfly = {str(self.butterfly).lower()};"
        )


DEFAULT = Tuning(8, 1, False)
TUNINGS = tuple(Tuning(*values) for values in product((1, 2, 4, 8), (1, 2, 4, 8), (False, True)))


class RmsnormGenerator:
    """One run's proposals. Only a validated index can influence device source."""

    def __init__(
        self, template: str, *, seed: int = 0,
        selector: Callable[[str, int], int] | None = None,
    ) -> None:
        if template.count(DEFAULT.constants()) != 1:
            raise ValueError("expected one RMSNorm tuning block in variants/block.cu")
        self.template = template
        self.seed = seed
        self.selector = selector
        self._tried: dict[str, Tuning] = {}

    def generate(
        self, parent: Candidate, *, iteration: int, feedback: Mapping[str, JsonValue],
    ) -> str:
        if iteration == 1:
            self._tried.clear()
            if parent.source == self.template:
                self._tried[parent.candidate_id] = DEFAULT
        current = self._tried.get(parent.candidate_id, DEFAULT)

        def priority(tuning: Tuning) -> tuple[int, bytes]:
            distance = sum(a != b for a, b in zip(tuning, current))
            key = f"{self.seed}:{parent.candidate_id}:{tuning}"
            return distance, sha256(key.encode()).digest()

        choices = sorted(set(TUNINGS) - set(self._tried.values()), key=priority)
        if not choices:
            raise ValueError("RMSNorm search space exhausted")
        index = 0
        if self.selector is not None:
            prompt = (
                "Choose an untested RMSNorm configuration for a fixed 256-thread "
                "CUDA block. Balance parallelism, independent FP32 accumulators "
                "and shuffle cost. Butterfly uses XOR instead of down shuffles. "
                "No hardware timing is available. Return only JSON with the "
                "zero-based integer choice.\n"
                + json.dumps({
                    "parent": parent.source,
                    "feedback": feedback,
                    "choices": [choice._asdict() for choice in choices],
                })
            )
            index = self.selector(prompt, len(choices))
            if type(index) is not int or not 0 <= index < len(choices):
                raise ValueError("model returned an invalid choice")
        selected = choices[index]
        source = self.template.replace(DEFAULT.constants(), selected.constants())
        self._tried[Candidate.from_source(source).candidate_id] = selected
        return source
