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
from kevolve.models import Candidate, EvaluationStatus
from kevolve.mutation import DeterministicMutationGenerator, MutationGenerator
from kevolve.ollama import OllamaEditor, OllamaSelector
from kevolve.rmsnorm import RmsnormGenerator, TUNINGS
from kevolve.rmsnorm_edit import RmsnormEditGenerator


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
        "--generator", choices=("smoke", "rmsnorm", "rmsnorm-edit"), default="smoke",
        help="smoke tests, RMSNorm tuning, or bounded model-written RMSNorm additions",
    )
    optimize.add_argument(
        "--ollama-model",
        help="use Ollama on 127.0.0.1:11434 for RMSNorm tuning or source edits",
    )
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
        "--benchmark-rmsnorm", action="store_true",
        help="verify on a physical GPU and rank by median CUDA event time",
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
    optimize.add_argument(
        "--artifacts",
        type=Path,
        help="save compiler logs and PTX per candidate here (CUDA backend only)",
    )
    return parser


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def optimize(args: argparse.Namespace) -> int:
    if args.iterations < 0:
        raise ValueError("--iterations must not be negative")
    if args.ollama_model is not None:
        if args.generator == "smoke" or not args.ollama_model.strip():
            raise ValueError("--ollama-model requires a model name and an RMSNorm generator")
    if args.generator == "rmsnorm-edit" and (not args.ollama_model or args.variant):
        raise ValueError("rmsnorm-edit requires --ollama-model and uses its own fixed block start")
    if args.backend == "cuda" and args.iterations and args.generator == "smoke":
        raise ValueError(
            "CUDA compile-only and verification runs require --iterations 0 "
            "or an RMSNorm generator"
        )
    if args.artifacts is not None and args.backend != "cuda":
        raise ValueError("--artifacts requires --backend cuda")
    workload = args.workload.resolve()
    if args.benchmark_rmsnorm and (args.backend != "cuda" or workload.name != "rmsnorm"):
        raise ValueError("--benchmark-rmsnorm requires --backend cuda and an rmsnorm workload")
    if args.verify_rmsnorm and (args.backend != "cuda" or workload.name != "rmsnorm"):
        raise ValueError("--verify-rmsnorm requires --backend cuda and an rmsnorm workload")
    candidate_path = workload / "candidate.cu"
    if args.generator == "rmsnorm-edit":
        candidate_path = workload / "variants/block.cu"
    if args.variant is not None:
        if not args.variant.isidentifier():
            raise ValueError("--variant must be a single identifier, e.g. block")
        candidate_path = workload / "variants" / f"{args.variant}.cu"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"missing initial candidate: {candidate_path}")

    run_id = _new_run_id()
    history_path = args.history or Path(".kevolve") / "runs" / f"{run_id}.json"
    initial = Candidate.from_source(candidate_path.read_text(encoding="utf-8"))
    generator: MutationGenerator
    gate = None
    if args.generator in ("rmsnorm", "rmsnorm-edit"):
        if workload.name != "rmsnorm" or args.variant not in (None, "block", "vector"):
            raise ValueError("the RMSNorm generators require the rmsnorm workload and a known variant")
        if args.generator == "rmsnorm-edit":
            generator = RmsnormEditGenerator(initial.source, OllamaEditor(args.ollama_model))
            initial = Candidate.from_source(generator.baseline)
        else:
            template = (workload / "variants" / f"{args.variant or 'block'}.cu").read_text(encoding="utf-8")
            limit = len(TUNINGS) - int(initial.source == template)
            if args.iterations > limit:
                raise ValueError(f"at most {limit} RMSNorm mutations available from this seed")
            generator = RmsnormGenerator(
                template, seed=args.seed, vectorized=args.variant == "vector",
                selector=OllamaSelector(args.ollama_model) if args.ollama_model else None,
            )
        if args.backend == "cuda" and not args.benchmark_rmsnorm:
            gate = EvaluationStatus.VERIFIED if args.verify_rmsnorm else EvaluationStatus.COMPILED
    else:
        generator = DeterministicMutationGenerator(seed=args.seed)
    evaluator = (
        MockEvaluator(seed=args.seed)
        if args.backend == "mock"
        else CudaEvaluator(
            architecture=args.architecture,
            verify_rmsnorm=args.verify_rmsnorm,
            benchmark_rmsnorm=args.benchmark_rmsnorm,
            seed=args.seed,
            timeout_seconds=args.compile_timeout,
            artifact_dir=args.artifacts,
        )
    )
    engine = EvolutionEngine(
        generator=generator,
        evaluator=evaluator,
        history_store=JsonHistoryStore(history_path),
        config=EvolutionConfig(
            iterations=args.iterations,
            population_size=args.population,
            advance_on=gate,
        ),
    )
    outcome = engine.run(
        initial, workload=workload, run_id=run_id,
        mutation_config={
            "generator": args.generator, "seed": args.seed,
            "ollama_model": args.ollama_model, "variant": args.variant,
        },
    )
    print(f"history: {history_path}")
    print(f"attempts: {len(outcome.history.attempts)}")
    if isinstance(generator, (RmsnormGenerator, RmsnormEditGenerator)):
        for record in outcome.history.attempts:
            identity = str(record.candidate["candidate_id"]) if record.candidate else "-"
            tuning = generator.tuning_for(identity) if isinstance(generator, RmsnormGenerator) else None
            details = tuning.label() if tuning else record.error or (
                "source edit" if record.iteration else "baseline"
            )
            if args.benchmark_rmsnorm and record.evaluation and record.status == "success":
                details += f"  median={record.evaluation['score']:.6f} ms"
            print(f"{record.iteration:2}  {identity}  {record.status}  {details}")
        if gate is not None:
            passed = sum(item.status == gate.value for item in outcome.history.attempts)
            print(f"{gate.value}: {passed}/{len(outcome.history.attempts)}; benchmark: not run")
            return int(passed != args.iterations + 1)
        if args.backend == "mock" and any(item.status != "success" for item in outcome.history.attempts):
            print("Mock run had failures. See history for details.")
            return 1
    if args.benchmark_rmsnorm:
        if len(outcome.population):
            best = outcome.population.best
            print(f"best: {best.candidate.candidate_id}  median={best.score:.6f} ms (CUDA events)")
        if any(item.status != "success" for item in outcome.history.attempts):
            print("CUDA benchmark had failures. See history for details.")
            return 1
        return 0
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
