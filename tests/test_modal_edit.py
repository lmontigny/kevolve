"""Test the source-edit worker protocol without Modal, Ollama or CUDA."""

from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.models import EvaluationResult, EvaluationStatus


ROOT = Path(__file__).resolve().parents[1]
EDIT = "float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);"


class ModalEditTests(unittest.TestCase):
    def setUp(self):
        modal = Mock()
        modal.is_local.return_value = False
        with patch.dict(sys.modules, {"modal": modal}):
            self.runner = runpy.run_path(str(ROOT / "scripts/modal_edit.py"))
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)

    def test_isolation_and_explicit_mock_results(self):
        for flag in ("block_network", "restrict_modal_access", "single_use_containers"):
            self.assertTrue(self.runner["WORKER"][flag])
        with patch("kevolve.ollama.OllamaEditor", return_value=Mock(return_value=EDIT)):
            report = self.runner["run_experiment"](ROOT, self.output, None)
        self.assertTrue(report["mock"])
        self.assertTrue(report["complete"])
        self.assertNotIn("repeats", report)
        self.assertEqual(len(report["search"]["attempts"]), 4)
        for entry in report["search"]["final_population"]:
            self.assertTrue(entry["result"]["is_mock"])

    def test_control_then_reversed_confirmations(self):
        for reject_control in (True, False):
            ids = []

            def evaluate(candidate):
                ids.append(candidate.candidate_id)
                rejected = reject_control and len(ids) == 1
                return EvaluationResult(
                    candidate.candidate_id,
                    EvaluationStatus.INCORRECT if rejected else EvaluationStatus.SUCCESS,
                    None if rejected else 1.0, "rmsnorm_median_ms", False,
                    {"benchmark": "not_run" if rejected else "measured",
                     "timing": {"gpu": "synthetic", "rows": 1024, "width": 4096,
                                "median_ms": 1.0}},
                )

            with (
                patch("kevolve.ollama.OllamaEditor", return_value=Mock(return_value=EDIT)),
                patch("kevolve.evaluator.CudaEvaluator") as cuda,
            ):
                cuda.return_value.environment.return_value = {}
                cuda.return_value.evaluate.side_effect = evaluate
                report = self.runner["run_experiment"](ROOT, self.output, "sm_90")
            self.assertEqual(report["complete"], reject_control)
            if reject_control:
                self.assertEqual(len(ids), 5)
                self.assertEqual(ids[1:3], ids[3:][::-1])
                self.assertNotEqual(ids[1], ids[2])
            else:
                self.assertEqual(len(ids), 1)
                self.assertNotIn("search", report)
