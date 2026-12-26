import subprocess
import unittest
from unittest.mock import patch

from kevolve.evaluator import CudaEvaluator, MockEvaluator
from kevolve.models import Candidate, EvaluationResult, EvaluationStatus


class MockEvaluatorTests(unittest.TestCase):
    def test_is_deterministic_and_explicitly_mock(self) -> None:
        candidate = Candidate.from_source("kernel source")

        first = MockEvaluator(seed=17).evaluate(candidate)
        second = MockEvaluator(seed=17).evaluate(candidate)

        self.assertEqual(first, second)
        self.assertEqual(first.status, EvaluationStatus.SUCCESS)
        self.assertEqual(first.metric, "mock_cost_units")
        self.assertTrue(first.is_mock)
        self.assertIn("not a GPU measurement", first.feedback["note"])

    def test_seed_changes_synthetic_score(self) -> None:
        candidate = Candidate.from_source("kernel source")
        self.assertNotEqual(
            MockEvaluator(seed=1).evaluate(candidate).score,
            MockEvaluator(seed=2).evaluate(candidate).score,
        )

    def test_failure_marker_returns_failure_without_score(self) -> None:
        candidate = Candidate.from_source("// KEVOLVE_MOCK_INCORRECT")
        result = MockEvaluator().evaluate(candidate)

        self.assertEqual(result.status, EvaluationStatus.INCORRECT)
        self.assertIsNone(result.score)
        self.assertTrue(result.is_mock)

    def test_rejects_non_finite_scores(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationResult(
                candidate_id="candidate",
                status=EvaluationStatus.SUCCESS,
                score=float("nan"),
                metric="mock_cost_units",
                is_mock=True,
            )


class CudaEvaluatorTests(unittest.TestCase):
    def test_compiles_candidate_without_claiming_correctness_or_score(self) -> None:
        calls = []

        def runner(command, **kwargs):
            calls.append((command, kwargs))
            source = (kwargs["cwd"] / "candidate.cu").read_text(encoding="utf-8")
            self.assertEqual(source, "__global__ void kernel() {}")
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="nvcc output",
                stderr="ptxas info",
            )

        candidate = Candidate.from_source("__global__ void kernel() {}")
        result = CudaEvaluator(
            architecture="sm_89",
            nvcc="/opt/cuda/bin/nvcc",
            runner=runner,
        ).evaluate(candidate)

        self.assertEqual(result.status, EvaluationStatus.COMPILED)
        self.assertIsNone(result.score)
        self.assertFalse(result.is_mock)
        self.assertFalse(result.successful)
        self.assertEqual(result.feedback["correctness"], "not_run")
        self.assertEqual(result.feedback["benchmark"], "not_run")
        command, options = calls[0]
        self.assertIn("--gpu-architecture=sm_89", command)
        self.assertEqual(command[-2:], ["--output-file", "candidate.cubin"])
        self.assertFalse(options["check"])

    def test_records_nvcc_failure_feedback(self) -> None:
        def runner(command, **kwargs):
            del kwargs
            return subprocess.CompletedProcess(
                command,
                2,
                stdout="",
                stderr="candidate.cu(1): error: expected a declaration",
            )

        result = CudaEvaluator(nvcc="nvcc", runner=runner).evaluate(
            Candidate.from_source("not cuda")
        )

        self.assertEqual(result.status, EvaluationStatus.COMPILE_ERROR)
        self.assertEqual(result.feedback["returncode"], 2)
        self.assertEqual(result.feedback["compilation"], "nvcc_failed")
        self.assertIn("expected a declaration", result.feedback["stderr"])

    def test_records_timeout(self) -> None:
        def runner(command, **kwargs):
            del kwargs
            raise subprocess.TimeoutExpired(command, 3, stderr=b"timed out")

        result = CudaEvaluator(
            timeout_seconds=3,
            nvcc="nvcc",
            runner=runner,
        ).evaluate(Candidate.from_source("kernel"))

        self.assertEqual(result.status, EvaluationStatus.COMPILE_ERROR)
        self.assertEqual(result.feedback["compilation"], "compile_timeout")
        self.assertEqual(result.feedback["stderr"], "timed out")

    def test_missing_nvcc_is_a_recorded_compile_failure(self) -> None:
        with patch("kevolve.evaluator.shutil.which", return_value=None):
            result = CudaEvaluator().evaluate(Candidate.from_source("kernel"))

        self.assertEqual(result.status, EvaluationStatus.COMPILE_ERROR)
        self.assertEqual(result.feedback["compilation"], "nvcc_not_found")
        self.assertFalse(result.is_mock)

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            CudaEvaluator(architecture="compute_89")
        with self.assertRaises(ValueError):
            CudaEvaluator(timeout_seconds=0)
        with self.assertRaises(ValueError):
            CudaEvaluator(timeout_seconds=float("nan"))


if __name__ == "__main__":
    unittest.main()
