"""Fixed-budget RMSNorm searches on a single CUDA worker."""

from collections.abc import Callable
from itertools import permutations
import json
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
FEEDBACK_ORDERS = tuple(permutations(("seeded", "timing", "compiler")))


def compare(
    root: Path, output: Path, architecture: str, model: str,
    selector: Callable[[str, int], int], *, three_way: bool = False, vectorized: bool = False,
) -> dict:
    """Keep the original paired protocol or run all six three-policy orders."""
    workload = root / "kernels/rmsnorm"
    template = (workload / "variants/block.cu").read_text(encoding="utf-8")
    initial = Candidate.from_source(RmsnormGenerator(template).source_for(START))
    if vectorized:
        template = (workload / "variants/vector.cu").read_text(encoding="utf-8")
    noop = Candidate.from_source((root / "tests/fixtures/rmsnorm_noop.cu").read_text())
    orders = FEEDBACK_ORDERS if three_way else tuple(
        ("seeded", "model") if i % 2 == 0 else ("model", "seeded")
        for i in range(len(SEEDS))
    )
    seeds = tuple(range(len(orders))) if three_way else SEEDS
    groups: list[dict] = []
    report = {
        "version": 2 if three_way else 1, "initial_id": initial.candidate_id,
        "proposals": PROPOSALS, "seeds": list(seeds), "model": model,
        "proposal_template": "vector" if vectorized else "block",
        "groups" if three_way else "pairs": groups, "complete": False,
    }

    def run(name: str, seed: int, candidate: Candidate, policy: str, iterations: int) -> dict:
        choices: list[int] = []
        prompts: list[str] = []
        use_model = policy in ("model", "timing", "compiler")

        def choose(prompt: str, count: int) -> int:
            prompts.append(prompt)
            if three_way:
                context = json.loads(prompt.split("\n", 1)[1])["feedback"]
                if "timing" not in context or ("resources" in context) != (policy == "compiler"):
                    raise ValueError(f"missing or unexpected feedback for {policy}")
            index = selector(prompt, count)
            if type(index) is int and 0 <= index < count:
                choices.append(index)
            return index

        generator = RmsnormGenerator(
            template, seed=seed, selector=choose if use_model else None,
            include_compiler=policy == "compiler", vectorized=vectorized,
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
                             "model": model if use_model else None},
        ).history.to_dict()
        if use_model:
            history["selected_indices"] = choices
            history["prompts"] = prompts
        return history

    control = report["control"] = run("control", 0, noop, "control", 0)
    attempt = control["attempts"][0]
    if (attempt["status"] != EvaluationStatus.INCORRECT.value or control["final_population"]
            or attempt["evaluation"]["score"] is not None
            or attempt["evaluation"]["feedback"].get("benchmark") != "not_run"):
        return report

    for seed, order in zip(seeds, orders):
        group = {"seed": seed, "order": list(order), "trials": {}, "complete": False}
        groups.append(group)
        for policy in order:
            prefix = f"{seed}-{policy}"
            history = run(prefix, seed, initial, policy, PROPOSALS)
            attempts = history["attempts"]
            failures = sum(a["status"] != "success" for a in attempts)
            trial = group["trials"][policy] = {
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
            winner_first = seed % 2 == 1 if three_way else policy == order[1]
            if winner_first:
                checks.reverse()
            for role, candidate in checks:
                repeat = run(f"{prefix}-{role}", seed, candidate, "confirmation", 0)
                trial[role + "_repeat"] = repeat
                repeated = repeat["attempts"][0]
                if not _measured(repeated):
                    return report
                trial[role + "_repeat_ms"] = repeated["evaluation"]["score"]
        group["complete"] = True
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
