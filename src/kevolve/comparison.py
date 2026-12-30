"""Paired, fixed-budget RMSNorm searches on a single CUDA worker."""

from collections.abc import Callable
from pathlib import Path

from kevolve.engine import EvolutionConfig, EvolutionEngine
from kevolve.evaluator import CudaEvaluator
from kevolve.history import JsonHistoryStore
from kevolve.models import Candidate, EvaluationStatus
from kevolve.rmsnorm import RmsnormGenerator, Tuning


# Fastest observed median in the original H100/B200 comparison.
START = Tuning(8, 1, True)
SEEDS = (0, 1, 2, 3)
PROPOSALS = 4


def compare(
    root: Path, output: Path, architecture: str, model: str,
    selector: Callable[[str, int], int],
) -> dict:
    """Return all histories, including partial trials. Only complete pairs qualify."""
    workload = root / "kernels/rmsnorm"
    template = (workload / "variants/block.cu").read_text(encoding="utf-8")
    initial = Candidate.from_source(RmsnormGenerator(template).source_for(START))
    noop = Candidate.from_source((root / "tests/fixtures/rmsnorm_noop.cu").read_text())
    report = {
        "version": 1, "initial_id": initial.candidate_id, "proposals": PROPOSALS,
        "seeds": list(SEEDS), "model": model, "pairs": [], "complete": False,
    }

    def run(name: str, seed: int, candidate: Candidate, policy: str, iterations: int) -> dict:
        choices: list[int] = []

        def choose(prompt: str, count: int) -> int:
            index = selector(prompt, count)
            if type(index) is int and 0 <= index < count:
                choices.append(index)
            return index

        generator = RmsnormGenerator(
            template, seed=seed, selector=choose if policy == "model" else None,
        )
        engine = EvolutionEngine(
            generator=generator,
            evaluator=CudaEvaluator(architecture=architecture, seed=seed, benchmark_rmsnorm=True),
            history_store=JsonHistoryStore(output / f"{name}.json"),
            config=EvolutionConfig(iterations=iterations),
        )
        history = engine.run(
            candidate, workload=workload, run_id=name,
            mutation_config={"seed": seed, "policy": policy,
                             "model": model if policy == "model" else None},
        ).history.to_dict()
        if policy == "model":
            history["selected_indices"] = choices
        return history

    control = report["control"] = run("control", 0, noop, "control", 0)
    attempt = control["attempts"][0]
    if (attempt["status"] != EvaluationStatus.INCORRECT.value or control["final_population"]
            or attempt["evaluation"]["score"] is not None
            or attempt["evaluation"]["feedback"].get("benchmark") != "not_run"):
        return report

    for index, seed in enumerate(SEEDS):
        order = ["seeded", "model"] if index % 2 == 0 else ["model", "seeded"]
        pair = {"seed": seed, "order": order, "trials": {}, "complete": False}
        report["pairs"].append(pair)
        for policy in order:
            prefix = f"{seed}-{policy}"
            history = run(prefix, seed, initial, policy, PROPOSALS)
            attempts = history["attempts"]
            failures = sum(a["status"] != "success" for a in attempts)
            trial = pair["trials"][policy] = {
                "history": history, "attempts": len(attempts), "failures": failures,
                "failure_rate": failures / len(attempts),
                "evaluations": sum(a["evaluation"] is not None for a in attempts),
            }
            if (len(attempts) != PROPOSALS + 1 or failures
                    or not all(_measured(a) for a in attempts)
                    or len({a["candidate"]["candidate_id"] for a in attempts}) != len(attempts)):
                return report

            best = history["final_population"][0]
            winner = Candidate.from_source(best["candidate"]["source"])
            trial.update(
                baseline_ms=attempts[0]["evaluation"]["score"],
                best_ms=best["result"]["score"],
                best_id=winner.candidate_id,
            )
            # Fresh timings never enter the search or change the winner.
            checks = [("baseline", initial), ("winner", winner)]
            if policy == order[1]:
                checks.reverse()
            for role, candidate in checks:
                repeat = run(f"{prefix}-{role}", seed, candidate, "confirmation", 0)
                trial[role + "_repeat"] = repeat
                repeated = repeat["attempts"][0]
                if not _measured(repeated):
                    return report
                trial[role + "_repeat_ms"] = repeated["evaluation"]["score"]
        pair["complete"] = True
    report["complete"] = True
    return report


def _measured(attempt: dict) -> bool:
    evaluation = attempt["evaluation"]
    return bool(
        evaluation and attempt["status"] == "success" and not evaluation["is_mock"]
        and evaluation["metric"] == "rmsnorm_median_ms"
        and evaluation["feedback"].get("benchmark") == "measured"
        and evaluation["feedback"].get("correctness") == "passed"
    )
