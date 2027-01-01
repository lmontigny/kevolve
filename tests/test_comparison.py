"""Offline protocol tests with synthetic evaluation results."""

from itertools import permutations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.comparison import PROPOSALS, SEEDS, START, balanced_order, compare
from kevolve.models import Candidate, EvaluationResult, EvaluationStatus
from kevolve.rmsnorm import RmsnormGenerator, TUNINGS, Tuning


ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def test_tuned_baseline_is_excluded_from_all_choices(self):
        template = (ROOT / "kernels/rmsnorm/variants/block.cu").read_text()
        generator = RmsnormGenerator(template)
        start = Candidate.from_source(generator.source_for(START))
        self.assertEqual(start.candidate_id, "3579dad74c53b3ed")
        proposals = {
            generator.generate(start, iteration=i, feedback={})
            for i in range(1, len(TUNINGS))
        }
        self.assertNotIn(start.source, proposals)
        self.assertEqual(len(proposals), 31)

    def simulate(self, selector, *, control_passes=False, mock=False, fail_repeat=False,
                 three_way=False, resources=True, vectorized=False, legacy_order=False,
                 increasing=False):
        calls = 0

        def evaluate(candidate):
            nonlocal calls
            calls += 1
            score = calls if increasing else 200 - calls
            failed = (calls == 1 and not control_passes) or (fail_repeat and calls == PROPOSALS + 3)
            return EvaluationResult(
                candidate.candidate_id,
                EvaluationStatus.INCORRECT if failed else EvaluationStatus.SUCCESS,
                None if failed else score,
                "rmsnorm_median_ms", mock and calls > 1,
                {"benchmark": "not_run" if failed else "measured",
                 "correctness": "failed" if failed else "passed",
                 "resources": {"kernels": {"rmsnorm_candidate": {"registers": 28}}}
                              if resources else None,
                 "held_out_seed": "hidden", "stderr": "raw compiler output",
                 "timing": {"gpu": "synthetic", "rows": 1024, "width": 4096,
                            "median_ms": score}},
            )

        with tempfile.TemporaryDirectory() as tmp, patch(
            "kevolve.comparison.CudaEvaluator",
        ) as factory:
            factory.return_value.environment.return_value = {}
            factory.return_value.evaluate.side_effect = evaluate
            report = compare(ROOT, Path(tmp), "sm_75", "test", selector,
                             three_way=three_way, vectorized=vectorized, legacy_order=legacy_order)
        return report, calls

    def test_balanced_cycles_cover_every_eligible_first_choice(self):
        for vectorized in (False, True):
            eligible = set(TUNINGS) if vectorized else set(TUNINGS) - {START}
            for cycle in range(2):
                first = set()
                for position in range(len(eligible)):
                    seed = cycle * len(eligible) + position
                    order = balanced_order(seed, vectorized=vectorized)
                    self.assertEqual(order, balanced_order(seed, vectorized=vectorized))
                    self.assertEqual(len(order), len(eligible))
                    self.assertEqual(set(order), eligible)
                    first.add(order[0])
                self.assertEqual(first, eligible)

    def test_invalid_proposal_order_is_rejected(self):
        template = (ROOT / "kernels/rmsnorm/variants/block.cu").read_text()
        for order in ((START, START), (Tuning(0, 1, False),)):
            with self.assertRaisesRegex(ValueError, "distinct supported tunings"):
                RmsnormGenerator(template, proposal_order=order)

    def test_three_policies_share_order_after_parents_diverge(self):
        def choose(prompt, count):
            feedback = json.loads(prompt.split("\n", 1)[1])["feedback"]
            return count - 1 if "resources" in feedback else 1

        for vectorized in (False, True):
            report, _ = self.simulate(choose, three_way=True, vectorized=vectorized, increasing=True)
            self.assertTrue(report["complete"])
            self.assertEqual(report["version"], 3)
            self.assertEqual(report["proposal_order"], "balanced")
            variant = "vector" if vectorized else "block"
            path = ROOT / f"kernels/rmsnorm/variants/{variant}.cu"
            generator = RmsnormGenerator(path.read_text())
            ids_by_tuning = {
                t: Candidate.from_source(generator.source_for(t)).candidate_id for t in TUNINGS
            }
            first = set()
            for group in report["groups"]:
                ids = group["candidate_order"]
                first.add(ids[0])
                self.assertNotIn(report["initial_id"], ids)
                self.assertEqual(len(ids), 32 if vectorized else 31)
                self.assertEqual(set(ids), set(ids_by_tuning.values()) - {report["initial_id"]})
                parents = {
                    t["history"]["attempts"][2]["parent_candidate_id"]
                    for t in group["trials"].values()
                }
                self.assertEqual(len(parents), 3)
                for policy, trial in group["trials"].items():
                    history = trial["history"]
                    remaining = ids.copy()
                    for i, attempt in enumerate(history["attempts"][1:]):
                        index = 0
                        if policy != "seeded":
                            context = json.loads(history["prompts"][i].split("\n", 1)[1])
                            offered = [ids_by_tuning[Tuning(**c)] for c in context["choices"]]
                            self.assertEqual(offered, remaining)
                            index = history["selected_indices"][i]
                        self.assertEqual(attempt["candidate"]["candidate_id"], remaining.pop(index))
            self.assertEqual(len(first), 6)

    def test_legacy_replay_starts_with_default_vector_for_every_seed(self):
        report, _ = self.simulate(Mock(return_value=0), three_way=True, vectorized=True,
                                  legacy_order=True)
        self.assertTrue(report["complete"])
        self.assertEqual(report["proposal_order"], "parent_distance")
        for group in report["groups"]:
            history = group["trials"]["seeded"]["history"]
            self.assertEqual(history["attempts"][1]["candidate"]["candidate_id"], "16cbe20ee5a34b63")
            self.assertNotIn("candidate_order", group)

    def test_equal_budgets_fresh_confirmations_and_reversed_order(self):
        select = Mock(return_value=1)
        report, calls = self.simulate(select)
        self.assertTrue(report["complete"])
        self.assertEqual(calls, 1 + len(SEEDS) * 2 * (1 + PROPOSALS + 2))
        self.assertEqual(select.call_count, len(SEEDS) * PROPOSALS)
        self.assertIn('"median_ms"', select.call_args.args[0])
        for i, pair in enumerate(report["pairs"]):
            self.assertEqual(pair["order"][0], "model" if i % 2 else "seeded")
            self.assertEqual(pair["seed"], SEEDS[i])
            proposals = pair["trials"]["seeded"]["history"]["attempts"][1:]
            self.assertEqual([a["candidate"]["candidate_id"] for a in proposals],
                             pair["candidate_order"][:PROPOSALS])
            self.assertEqual(pair["trials"]["model"]["history"]["selected_indices"], [1] * PROPOSALS)
            for trial in pair["trials"].values():
                attempts = trial["history"]["attempts"]
                self.assertEqual(attempts[0]["candidate"]["candidate_id"], report["initial_id"])
                self.assertEqual(trial["evaluations"], PROPOSALS + 1)
                self.assertEqual(trial["failure_rate"], 0)
                self.assertEqual(trial["best_ms"], attempts[-1]["evaluation"]["score"])
                self.assertLess(trial["winner_repeat_ms"], trial["best_ms"])
                for role, expected in (("winner", trial["best_id"]), ("baseline", report["initial_id"])):
                    repeated = trial[role + "_repeat"]["attempts"]
                    self.assertEqual(repeated[0]["candidate"]["candidate_id"], expected)

    def test_control_mock_and_failed_confirmation_stop_ranking(self):
        for options, expected in (
            ({"control_passes": True}, 1),
            ({"mock": True}, 2 + PROPOSALS),
            ({"fail_repeat": True}, 3 + PROPOSALS),
        ):
            report, calls = self.simulate(Mock(), **options)
            self.assertFalse(report["complete"])
            self.assertEqual(calls, expected)

    def test_failed_choices_are_recorded_without_replacement_or_comparison(self):
        report, _ = self.simulate(Mock(side_effect=TimeoutError("model timeout")))
        self.assertFalse(report["complete"])
        pair = report["pairs"][0]
        self.assertFalse(pair["complete"])
        trial = pair["trials"]["model"]
        self.assertEqual(trial["evaluations"], 1)
        self.assertEqual(trial["failures"], PROPOSALS)
        self.assertEqual(trial["failure_rate"], PROPOSALS / (1 + PROPOSALS))
        self.assertEqual(trial["history"]["attempts"][-1]["status"], "mutation_error")
        self.assertNotIn("best_ms", trial)

    def test_three_way_balances_orders_and_isolates_resources(self):
        selector = Mock(return_value=0)
        report, calls = self.simulate(selector, three_way=True)
        self.assertTrue(report["complete"])
        self.assertEqual(report["seeds"], list(range(6)))
        groups = report["groups"]
        self.assertEqual({tuple(g["order"]) for g in groups},
                         set(permutations(("seeded", "timing", "compiler"))))
        self.assertEqual(calls, 1 + 6 * 3 * (1 + PROPOSALS + 2))
        self.assertEqual(selector.call_count, 6 * 2 * PROPOSALS)
        for group in groups:
            trials = group["trials"]
            for name, trial in trials.items():
                self.assertEqual(trial["evaluations"], PROPOSALS + 1)
                self.assertEqual(trial["best_id"], trials["seeded"]["best_id"])
                self.assertEqual(trial["winner_repeat_ms"] < trial["baseline_repeat_ms"],
                                 group["seed"] % 2 == 0)
                if name == "seeded":
                    self.assertNotIn("prompts", trial["history"])
                    continue
                prompts = trial["history"]["prompts"]
                self.assertEqual(len(prompts), PROPOSALS)
                for prompt in prompts:
                    self.assertNotIn("hidden", prompt)
                    self.assertNotIn("raw compiler output", prompt)
                    feedback = json.loads(prompt.split("\n", 1)[1])["feedback"]
                    self.assertIn("timing", feedback)
                    self.assertEqual("resources" in feedback, name == "compiler")

    def test_missing_compiler_data_cannot_be_ranked(self):
        report, _ = self.simulate(Mock(return_value=0), three_way=True, resources=False)
        self.assertFalse(report["complete"])
        trial = report["groups"][0]["trials"]["compiler"]
        self.assertEqual(trial["failures"], PROPOSALS)
        self.assertNotIn("best_id", trial)

    def test_vector_search_keeps_the_original_scalar_baseline(self):
        report, _ = self.simulate(Mock(return_value=0), three_way=True, vectorized=True)
        self.assertTrue(report["complete"])
        self.assertEqual(report["initial_id"], "3579dad74c53b3ed")
        self.assertEqual(report["proposal_template"], "vector")
        for group in report["groups"]:
            for policy, trial in group["trials"].items():
                history = trial["history"]
                if policy != "seeded":
                    self.assertIn("caches one vector", history["prompts"][0])
                baseline, *proposals = history["attempts"]
                self.assertEqual(baseline["candidate"]["candidate_id"], report["initial_id"])
                for attempt in proposals:
                    self.assertIn("float4 cached", attempt["candidate"]["source"])
