"""Measure a fixed RMSNorm source pair across shapes, independent of search."""

from pathlib import Path
from statistics import median

from kevolve.benchmark import RMSNORM_SHAPES
from kevolve.comparison import START
from kevolve.environment import host_environment
from kevolve.evaluator import CudaEvaluator
from kevolve.models import Candidate, EvaluationStatus
from kevolve.rmsnorm import RmsnormGenerator


REPEATS = 6
BLOCK_ID = "3579dad74c53b3ed"
VECTOR_ID = "16cbe20ee5a34b63"


def measure_transfer(root: Path, architecture: str) -> dict:
    """Stop on the first invalid result, retaining the control and all attempts."""
    variants = root / "kernels/rmsnorm/variants"
    block = RmsnormGenerator((variants / "block.cu").read_text()).source_for(START)
    candidates = {
        "block": Candidate.from_source(block),
        "vector": Candidate.from_source((variants / "vector.cu").read_text()),
    }
    if (candidates["block"].candidate_id, candidates["vector"].candidate_id) != (
        BLOCK_ID, VECTOR_ID
    ):
        raise ValueError("fixed RMSNorm transfer sources changed")
    noop = Candidate.from_source((root / "tests/fixtures/rmsnorm_noop.cu").read_text())
    report = {
        "version": 1, "complete": False, "repeats": REPEATS, "host": host_environment(),
        "sources": {name: candidate.to_dict() for name, candidate in candidates.items()},
        "cases": [],
    }
    for shape in RMSNORM_SHAPES:
        evaluator = CudaEvaluator(
            architecture=architecture, benchmark_rmsnorm=True, benchmark_shape=shape, seed=0,
        )
        control = evaluator.evaluate(noop)
        case = {
            "shape": list(shape), "environment": evaluator.environment(),
            "control": control.to_dict(), "pairs": [],
        }
        report["cases"].append(case)
        if (control.is_mock or control.status != EvaluationStatus.INCORRECT
                or control.feedback.get("benchmark") != "not_run"):
            return report
        for index in range(REPEATS):
            order = ("block", "vector") if index % 2 == 0 else ("vector", "block")
            results = {}
            case["pairs"].append({"order": list(order), "results": results})
            for name in order:
                result = evaluator.evaluate(candidates[name])
                results[name] = result.to_dict()
                if (not result.successful or result.is_mock or result.metric != "rmsnorm_median_ms"
                        or result.feedback.get("benchmark") != "measured"
                        or result.feedback.get("correctness") != "passed"):
                    return report
    report["complete"] = True
    return report


def summarize_transfer(report: dict) -> list[dict]:
    """Summarize paired ratios separately. Never combine scores across shapes."""
    if not report["complete"]:
        raise ValueError("incomplete transfer report")
    rows = []
    for case in report["cases"]:
        pairs = [pair["results"] for pair in case["pairs"]]
        block = [pair["block"]["score"] for pair in pairs]
        vector = [pair["vector"]["score"] for pair in pairs]
        ratios = [b / v for b, v in zip(block, vector)]
        rows.append({
            "shape": case["shape"], "block_ms": median(block), "vector_ms": median(vector),
            "median_ratio": median(ratios), "vector_wins": sum(r > 1 for r in ratios),
        })
    return rows
