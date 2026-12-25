import unittest

from kevolve.models import Candidate, EvaluatedCandidate, EvaluationResult, EvaluationStatus
from kevolve.population import MAX_POPULATION, Population


def entry(source: str, score: float) -> EvaluatedCandidate:
    candidate = Candidate.from_source(source)
    result = EvaluationResult(
        candidate_id=candidate.candidate_id,
        status=EvaluationStatus.SUCCESS,
        score=score,
        metric="test_cost",
        is_mock=True,
    )
    return EvaluatedCandidate(candidate, result)


class PopulationTests(unittest.TestCase):
    def test_retains_only_lowest_scores(self) -> None:
        population = Population(2)
        population.add(entry("slow", 9.0))
        population.add(entry("fast", 1.0))
        population.add(entry("medium", 5.0))

        self.assertEqual([item.score for item in population], [1.0, 5.0])
        self.assertEqual(population.best.score, 1.0)

    def test_rejects_capacity_above_project_limit(self) -> None:
        with self.assertRaises(ValueError):
            Population(MAX_POPULATION + 1)

    def test_population_entry_must_be_successful(self) -> None:
        candidate = Candidate.from_source("bad")
        result = EvaluationResult(
            candidate_id=candidate.candidate_id,
            status=EvaluationStatus.COMPILE_ERROR,
            score=None,
            metric="test_cost",
            is_mock=True,
        )
        with self.assertRaises(ValueError):
            EvaluatedCandidate(candidate, result)


if __name__ == "__main__":
    unittest.main()
