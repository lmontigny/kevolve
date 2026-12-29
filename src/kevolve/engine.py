"""Backend-independent evolutionary search orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kevolve.environment import host_environment
from kevolve.evaluator import Evaluator
from kevolve.history import (
    AttemptRecord,
    JsonHistoryStore,
    RunHistory,
    evaluated_attempt,
    population_snapshot,
)
from kevolve.models import (
    Candidate, EvaluatedCandidate, EvaluationResult, EvaluationStatus, JsonValue,
)
from kevolve.mutation import MutationGenerator
from kevolve.population import Population


@dataclass(frozen=True, slots=True)
class EvolutionConfig:
    iterations: int = 30
    population_size: int = 5
    advance_on: EvaluationStatus | None = None

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError("iterations must not be negative")
        if not 1 <= self.population_size <= 5:
            raise ValueError("population size must be between 1 and 5")
        if self.advance_on not in (None, EvaluationStatus.COMPILED, EvaluationStatus.VERIFIED):
            raise ValueError("only compiled or verified candidates can advance unscored")


@dataclass(frozen=True, slots=True)
class EvolutionOutcome:
    history: RunHistory
    population: Population


class EvolutionEngine:
    def __init__(
        self,
        *,
        generator: MutationGenerator,
        evaluator: Evaluator,
        history_store: JsonHistoryStore,
        config: EvolutionConfig,
    ) -> None:
        self._generator = generator
        self._evaluator = evaluator
        self._history_store = history_store
        self._config = config

    def run(
        self,
        initial: Candidate,
        *,
        workload: Path,
        run_id: str,
        mutation_config: dict[str, JsonValue] | None = None,
    ) -> EvolutionOutcome:
        history = RunHistory(
            run_id=run_id,
            workload=str(workload),
            config={
                "iterations": self._config.iterations,
                "population_size": self._config.population_size,
            },
            environment=self._environment(),
        )
        if mutation_config is not None:
            history.config["mutation"] = mutation_config
        gate = self._config.advance_on
        if gate is not None:
            history.config["advance_on"] = gate.value
        population = Population(self._config.population_size)

        # An unscored run follows one lineage. Passing the requested gate
        # supplies a new parent, never a fitness score or a population entry.
        unscored: tuple[Candidate, EvaluationResult] | None = None
        baseline_result = self._evaluate_and_record(history, 0, initial)
        if baseline_result is not None and baseline_result.successful:
            population.add(EvaluatedCandidate(initial, baseline_result))
        elif baseline_result is not None and baseline_result.status is gate:
            unscored = initial, baseline_result
        self._checkpoint(history, population)

        for iteration in range(1, self._config.iterations + 1):
            if len(population):
                entry = population.parent_for_iteration(iteration)
                parent, evaluation = entry.candidate, entry.result
            elif unscored is not None:
                parent, evaluation = unscored
            else:
                break
            feedback = dict(evaluation.feedback)
            last = history.attempts[-1]
            if last.status not in ("success", "compiled", "verified"):
                feedback["last_failure"] = last.status
                if last.candidate:
                    feedback["last_failed_id"] = last.candidate["candidate_id"]
                if last.evaluation:
                    feedback["last_diagnostics"] = last.evaluation["feedback"]
            try:
                source = self._generator.generate(
                    parent,
                    iteration=iteration,
                    feedback=feedback,
                )
                candidate = Candidate.from_source(
                    source,
                    parent_id=parent.candidate_id,
                    generation=parent.generation + 1,
                )
            except Exception as exc:
                history.attempts.append(
                    AttemptRecord(
                        iteration=iteration,
                        parent_candidate_id=parent.candidate_id,
                        status="mutation_error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                self._checkpoint(history, population)
                continue

            result = self._evaluate_and_record(history, iteration, candidate)
            if result is not None and result.successful:
                population.add(EvaluatedCandidate(candidate, result))
            elif result is not None and result.status is gate:
                unscored = candidate, result
            self._checkpoint(history, population)

        return EvolutionOutcome(history=history, population=population)

    def _environment(self) -> dict[str, JsonValue]:
        environment: dict[str, JsonValue] = {"host": host_environment()}
        try:
            environment["evaluator"] = self._evaluator.environment()
        except Exception as exc:
            environment["evaluator"] = {"error": f"{type(exc).__name__}: {exc}"}
        return environment

    def _checkpoint(self, history: RunHistory, population: Population) -> None:
        history.final_population = population_snapshot(list(population))
        self._history_store.save(history)

    def _evaluate_and_record(
        self,
        history: RunHistory,
        iteration: int,
        candidate: Candidate,
    ) -> EvaluationResult | None:
        try:
            result = self._evaluator.evaluate(candidate)
            if result.candidate_id != candidate.candidate_id:
                raise ValueError("evaluator returned a mismatched candidate identifier")
        except Exception as exc:
            history.attempts.append(
                AttemptRecord(
                    iteration=iteration,
                    parent_candidate_id=candidate.parent_id,
                    status="evaluator_error",
                    candidate=candidate.to_dict(),
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            return None
        history.attempts.append(evaluated_attempt(iteration, candidate, result))
        return result
