"""Bounded CUDA mutations for the RMSNorm block and vector kernels."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from hashlib import sha256
from itertools import product
import json
from typing import NamedTuple

from kevolve.models import Candidate, JsonValue
from kevolve.ptxas import summarize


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

    def label(self) -> str:
        shuffle = "xor" if self.butterfly else "down"
        return f"warps={self.warps} accumulators={self.accumulators} shuffle={shuffle}"


DEFAULT = Tuning(8, 1, False)
TUNINGS = tuple(Tuning(*values) for values in product((1, 2, 4, 8), (1, 2, 4, 8), (False, True)))


def _model_feedback(
    feedback: Mapping[str, JsonValue], *, include_compiler: bool = True,
) -> dict[str, JsonValue]:
    """Keep held-out seeds, inputs, and host commands in local history only."""
    keys = ("architecture", "compilation", "correctness", "benchmark", "last_failure")
    result = {key: feedback[key] for key in keys if key in feedback}
    timing = feedback.get("timing")
    if feedback.get("benchmark") == "measured" and isinstance(timing, dict):
        result["timing"] = {
            key: timing[key] for key in ("gpu", "rows", "width", "median_ms")
        }
    if include_compiler and feedback.get("compilation") == "nvcc_failed":
        result["compiler_error"] = str(feedback.get("stderr", ""))[:2000]
    resources = summarize(feedback.get("resources"), "rmsnorm_candidate")
    if include_compiler and resources is not None:
        result["resources"] = resources
    run = feedback.get("harness_run")
    if isinstance(run, dict):
        diagnostic = str(run.get("stderr", ""))
        if diagnostic.startswith("public "):
            result["public_mismatch"] = diagnostic[:256]
    return result


class RmsnormGenerator:
    """One run's proposals. Only a validated index can influence device source."""

    def __init__(
        self, template: str, *, seed: int = 0,
        selector: Callable[[str, int], int] | None = None,
        include_compiler: bool = True,
        vectorized: bool = False,
        proposal_order: tuple[Tuning, ...] | None = None,
    ) -> None:
        if template.count(DEFAULT.constants()) != 1:
            raise ValueError("expected one RMSNorm tuning block in the template")
        if proposal_order is not None and (
            len(set(proposal_order)) != len(proposal_order)
            or not set(proposal_order).issubset(TUNINGS)
        ):
            raise ValueError("proposal order requires distinct supported tunings")
        self.template = template
        self.seed = seed
        self.selector = selector
        self.include_compiler = include_compiler
        self.vectorized = vectorized
        self.proposal_order = proposal_order
        self._tried: dict[str, Tuning] = {}

    def tuning_for(self, candidate_id: str) -> Tuning | None:
        return self._tried.get(candidate_id)

    def source_for(self, tuning: Tuning) -> str:
        if tuning not in TUNINGS:
            raise ValueError("unsupported RMSNorm tuning")
        return self.template.replace(DEFAULT.constants(), tuning.constants())

    def generate(
        self, parent: Candidate, *, iteration: int, feedback: Mapping[str, JsonValue],
    ) -> str:
        if iteration == 1:
            self._tried.clear()
            for tuning in TUNINGS:
                if parent.source == self.source_for(tuning):
                    self._tried[parent.candidate_id] = tuning
                    break
        current = self.tuning_for(parent.candidate_id) or DEFAULT

        def priority(tuning: Tuning) -> tuple[int, bytes]:
            distance = sum(a != b for a, b in zip(tuning, current))
            key = f"{self.seed}:{parent.candidate_id}:{tuning}"
            return distance, sha256(key.encode()).digest()

        tried = set(self._tried.values())
        if self.proposal_order is None:
            choices = sorted(set(TUNINGS) - tried, key=priority)
        else:
            # A comparison fixes the relative order even when policies choose different parents.
            choices = [t for t in self.proposal_order if t not in tried]
        if not choices:
            raise ValueError("RMSNorm search space exhausted")
        index = 0
        if self.selector is not None:
            previous = self.tuning_for(str(feedback.get("last_failed_id")))
            diagnostics = feedback.get("last_diagnostics")
            tuning_hint = (
                "Choose a float4 kernel. Each accumulator caches one vector per "
                "active thread for reuse. Excess vectors are read twice. "
                "Balance memory traffic, register use and active warps. "
                if self.vectorized else
                "Balance parallelism, independent FP32 accumulators and shuffle cost. "
            )
            prompt = (
                "Choose an untested RMSNorm configuration for a fixed 256-thread "
                "CUDA block. " + tuning_hint + "Butterfly uses XOR instead of down shuffles. "
                "Minimize median_ms when hardware timing is available. Return only JSON with the "
                "zero-based integer choice.\n"
                + json.dumps({
                    "parent": parent.source,
                    "feedback": _model_feedback(feedback, include_compiler=self.include_compiler),
                    "last_diagnostics": (
                        _model_feedback(diagnostics, include_compiler=self.include_compiler)
                        if isinstance(diagnostics, dict) else None
                    ),
                    "failed_tuning": previous._asdict() if previous else None,
                    "choices": [choice._asdict() for choice in choices],
                })
            )
            index = self.selector(prompt, len(choices))
            if type(index) is not int or not 0 <= index < len(choices):
                raise ValueError("model returned an invalid choice")
        selected = choices[index]
        source = self.source_for(selected)
        self._tried[Candidate.from_source(source).candidate_id] = selected
        return source
