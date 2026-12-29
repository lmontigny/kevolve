"""Command-line interface for kevolve."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import uuid

from kevolve.engine import EvolutionConfig, EvolutionEngine
from kevolve.evaluator import CudaEvaluator, MockEvaluator
from kevolve.history import JsonHistoryStore
from kevolve.models import Candidate
from kevolve.mutation import DeterministicMutationGenerator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kevolve")
    subparsers = parser.add_subparsers(dest="command", required=True)
    optimize = subparsers.add_parser("optimize", help="optimize a kernel workload")
    optimize.add_argument("workload", type=Path)
    optimize.add_argument(
        "--variant",
        help="start from variants/NAME.cu in the workload (default: candidate.cu)",
        metavar="NAME",
    )
    optimize.add_argument("--iterations", type=int, default=30)
    optimize.add_argument("--population", type=int, choices=range(1, 6), default=5)
    optimize.add_argument("--seed", type=int, default=0)
    optimize.add_argument(
        "--backend",
        choices=("mock", "cuda"),
        default="mock",
        help="evaluation backend (cuda defaults to compile-only)",
    )
    optimize.add_argument(
        "--verify-rmsnorm",
        action="store_true",
        help="run the fixed RMSNorm correctness checks after CUDA compilation",
    )
    optimize.add_argument(
        "--architecture",
        default="sm_89",
        help="CUDA target architecture (default: sm_89)",
    )
    optimize.add_argument(
        "--compile-timeout",
        type=float,
        default=60.0,
        help="timeout per CUDA compiler or checker process in seconds (default: 60)",
    )
    optimize.add_argument(
        "--history",
        type=Path,
        help="history JSON path (default: .kevolve/runs/<run-id>.json)",
    )
    return parser


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def optimize(args: argparse.Namespace) -> int:
    if args.iterations < 0:
        raise ValueError("--iterations must not be negative")
    if args.backend == "cuda" and args.iterations != 0:
        raise ValueError(
            "CUDA compile-only and verification runs require --iterations 0"
        )
    workload = args.workload.resolve()
    if args.verify_rmsnorm and (args.backend != "cuda" or workload.name != "rmsnorm"):
        raise ValueError("--verify-rmsnorm requires --backend cuda and an rmsnorm workload")
    candidate_path = workload / "candidate.cu"
    if args.variant is not None:
        if not args.variant.isidentifier():
            raise ValueError("--variant must be a single identifier, e.g. block")
        candidate_path = workload / "variants" / f"{args.variant}.cu"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"missing initial candidate: {candidate_path}")

    run_id = _new_run_id()
    history_path = args.history or Path(".kevolve") / "runs" / f"{run_id}.json"
    initial = Candidate.from_source(candidate_path.read_text(encoding="utf-8"))
    evaluator = (
        MockEvaluator(seed=args.seed)
        if args.backend == "mock"
        else CudaEvaluator(
            architecture=args.architecture,
            verify_rmsnorm=args.verify_rmsnorm,
            seed=args.seed,
            timeout_seconds=args.compile_timeout,
        )
    )
    engine = EvolutionEngine(
        generator=DeterministicMutationGenerator(seed=args.seed),
        evaluator=evaluator,
        history_store=JsonHistoryStore(history_path),
        config=EvolutionConfig(
            iterations=args.iterations,
            population_size=args.population,
        ),
    )
    outcome = engine.run(initial, workload=workload, run_id=run_id)
    print(f"history: {history_path}")
    print(f"attempts: {len(outcome.history.attempts)}")
    if args.backend == "cuda":
        attempt = outcome.history.attempts[0]
        if attempt.status == "verified":
            print("RMSNorm correctness: passed; benchmark: not run")
            return 0
        if attempt.status == "incorrect":
            print("RMSNorm correctness: failed; see history feedback")
            return 1
        if attempt.status in ("runtime_error", "evaluator_error"):
            print("CUDA evaluation error; see history feedback")
            return 1
        if attempt.status == "compiled":
            assert attempt.candidate is not None
            print(
                f"compiled: {attempt.candidate['candidate_id']} "
                f"architecture={args.architecture}"
            )
            print("correctness: not run; benchmark: not run")
            return 0
        print("CUDA compilation failed; see history feedback")
        return 1
    if len(outcome.population):
        best = outcome.population.best
        print(
            f"best: {best.candidate.candidate_id} "
            f"score={best.score:.4f} {best.result.metric} (mock)"
        )
    else:
        print("no successful candidates")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "optimize":
            return optimize(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    sys.exit(main())
