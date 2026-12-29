import json
from pathlib import Path
import tempfile
import unittest

from kevolve.engine import EvolutionConfig, EvolutionEngine
from kevolve.evaluator import MockEvaluator
from kevolve.history import JsonHistoryStore
from kevolve.models import Candidate


class ScriptedGenerator:
    def generate(self, parent, *, iteration, feedback):
        del feedback
        if iteration == 2:
            raise RuntimeError("generator unavailable")
        suffix = "KEVOLVE_MOCK_COMPILE_ERROR" if iteration == 3 else "valid"
        return f"{parent.source}\n// {suffix} {iteration}\n"


class RaisingEvaluator:
    def evaluate(self, candidate):
        raise OSError(f"cannot evaluate {candidate.candidate_id}")

    def environment(self):
        raise RuntimeError("probe failed")


class EvolutionEngineTests(unittest.TestCase):
    def test_records_successes_and_failures_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            engine = EvolutionEngine(
                generator=ScriptedGenerator(),
                evaluator=MockEvaluator(seed=4),
                history_store=JsonHistoryStore(path),
                config=EvolutionConfig(iterations=4, population_size=2),
            )

            outcome = engine.run(
                Candidate.from_source("initial"),
                workload=Path("kernels/rmsnorm"),
                run_id="test-run",
            )

            self.assertEqual(len(outcome.history.attempts), 5)
            self.assertEqual(
                [attempt.status for attempt in outcome.history.attempts],
                ["success", "success", "mutation_error", "compile_error", "success"],
            )
            self.assertLessEqual(len(outcome.population), 2)

            persisted = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["version"], 2)
            environment = persisted["environment"]
            self.assertEqual(environment["evaluator"]["backend"], "mock")
            self.assertIn("python_version", environment["host"])
            self.assertEqual(persisted["run_id"], "test-run")
            self.assertEqual(len(persisted["attempts"]), 5)
            self.assertEqual(
                len(persisted["final_population"]), len(outcome.population)
            )

    def test_failed_baseline_is_recorded_and_stops_search(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            engine = EvolutionEngine(
                generator=ScriptedGenerator(),
                evaluator=MockEvaluator(),
                history_store=JsonHistoryStore(path),
                config=EvolutionConfig(iterations=3, population_size=1),
            )

            outcome = engine.run(
                Candidate.from_source("KEVOLVE_MOCK_INCORRECT"),
                workload=Path("workload"),
                run_id="failed-run",
            )

            self.assertEqual(len(outcome.history.attempts), 1)
            self.assertEqual(outcome.history.attempts[0].status, "incorrect")
            self.assertEqual(len(outcome.population), 0)
            self.assertTrue(path.is_file())

    def test_evaluator_exception_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"
            engine = EvolutionEngine(
                generator=ScriptedGenerator(),
                evaluator=RaisingEvaluator(),
                history_store=JsonHistoryStore(path),
                config=EvolutionConfig(iterations=3, population_size=1),
            )

            outcome = engine.run(
                Candidate.from_source("initial"),
                workload=Path("workload"),
                run_id="evaluator-error-run",
            )

            self.assertEqual(len(outcome.history.attempts), 1)
            attempt = outcome.history.attempts[0]
            self.assertEqual(attempt.status, "evaluator_error")
            self.assertIn("OSError", attempt.error)
            self.assertEqual(attempt.candidate["source"], "initial")
            self.assertTrue(path.is_file())
            self.assertEqual(
                outcome.history.environment["evaluator"],
                {"error": "RuntimeError: probe failed"},
            )


if __name__ == "__main__":
    unittest.main()
