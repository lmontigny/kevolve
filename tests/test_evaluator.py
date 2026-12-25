import unittest

from kevolve.evaluator import MockEvaluator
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


if __name__ == "__main__":
    unittest.main()
