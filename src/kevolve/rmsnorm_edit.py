"""Model-written CUDA for one per-thread RMSNorm reduction statement."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
import json
import re

from kevolve.models import Candidate, JsonValue
from kevolve.rmsnorm import RmsnormGenerator, Tuning, _model_feedback


# The four-accumulator XOR kernel from seed 3 of the paired experiment.
START = Tuning(8, 4, True)
FOLD = """    float sum = sums[0];
    #pragma unroll
    for (int i = 1; i < kAccumulators; ++i) sum += sums[i];"""


def parse_fold(statement: str) -> tuple[str, str]:
    """Return trusted CUDA and a key invariant to swapping addition operands."""
    if not isinstance(statement, str) or len(statement) > 160:
        raise ValueError("expected one short CUDA statement")
    match = re.fullmatch(r"float sum *=((?:sums\[[0-3]\]|[()+ ])+);", statement.strip())
    if not match:
        raise ValueError("expected float sum = ...; with only sums[0..3], + and parentheses")
    try:
        tree = ast.parse(match[1].strip(), mode="eval")
    except SyntaxError:
        raise ValueError("invalid addition tree") from None
    used = set()

    def render(node: ast.AST) -> tuple[str, str]:
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "sums" and isinstance(node.slice, ast.Constant)):
            index = node.slice.value
            if index in used:
                raise ValueError("each accumulator must occur exactly once")
            used.add(index)
            return f"sums[{index}]", str(index)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, a = render(node.left)
            right, b = render(node.right)
            return f"({left} + {right})", f"({min(a, b)}+{max(a, b)})"
        raise ValueError("only binary addition is allowed")

    expression, key = render(tree.body)
    if used != {0, 1, 2, 3}:
        raise ValueError("use all four accumulators")
    return f"    float sum = {expression};", key


class RmsnormEditGenerator:
    """Replace the original fold only. Never interpolate a raw reply into CUDA."""

    def __init__(self, template: str, propose: Callable[[str], str]) -> None:
        self.baseline = RmsnormGenerator(template).source_for(START)
        if self.baseline.count(FOLD) != 1:
            raise ValueError("expected one approved RMSNorm accumulator fold")
        self.propose = propose
        self._seen: set[str] = set()
        self._accepted: dict[str, str] = {}
        self._rejection = ""

    def generate(
        self, parent: Candidate, *, iteration: int, feedback: Mapping[str, JsonValue],
    ) -> str:
        if iteration == 1:
            self._seen = {parse_fold("float sum = sums[0]+sums[1]+sums[2]+sums[3];")[1]}
            self._accepted.clear()
            self._rejection = ""
        if parent.source != self.baseline and parent.source not in self._accepted:
            raise ValueError("unrecognized fold parent")
        prompt = (
            "Optimize the per-thread reduction in this CUDA RMSNorm kernel. "
            "Replace only the marked fold with ONE CUDA statement: float sum = ...; "
            "Use sums[0], sums[1], sums[2], sums[3] exactly once each. "
            "Write two independent pairwise sums to shorten the dependency chain. "
            "Use the form float sum = (A + B) + (C + D); replacing each letter "
            "with a different array element. Choose a new pairing each time. "
            "Return JSON with just the string field statement.\n"
            + json.dumps({
                "parent": parent.source,
                "replace": self._accepted.get(parent.source, FOLD),
                "already_tried": list(self._accepted.values()),
                "previous_rejection": self._rejection,
                "feedback": _model_feedback(feedback),
            })
        )
        self._rejection = ""
        statement = self.propose(prompt)
        try:
            fold, key = parse_fold(statement)
            if key in self._seen:
                raise ValueError("duplicate reduction tree, try different pairs")
        except ValueError as exc:
            self._rejection = str(exc)[:160]
            raise ValueError(f"{self._rejection}. Received {str(statement)[:160]!r}") from exc
        self._seen.add(key)
        source = self.baseline.replace(FOLD, fold)
        self._accepted[source] = fold
        return source
