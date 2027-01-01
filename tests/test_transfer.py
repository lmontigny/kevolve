"""Exercise the fixed comparison with synthetic responses and no CUDA tools."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

from kevolve.models import EvaluationResult, EvaluationStatus
from kevolve.transfer import BLOCK_ID, VECTOR_ID, measure_transfer, summarize_transfer


ROOT = Path(__file__).resolve().parents[1]


class TransferTests(unittest.TestCase):
    def simulate(self, *, bad_control=False, fail_at=None, mock=False):
        calls = []

        def evaluate(candidate):
            calls.append(candidate.candidate_id)
            control = candidate.candidate_id not in (BLOCK_ID, VECTOR_ID)
            failed = (control and not bad_control) or len(calls) == fail_at
            return EvaluationResult(
                candidate.candidate_id,
                EvaluationStatus.INCORRECT if failed else EvaluationStatus.SUCCESS,
                None if failed else (3 if candidate.candidate_id == BLOCK_ID else 2),
                "rmsnorm_median_ms", mock and not control,
                {"benchmark": "not_run" if failed else "measured",
                 "correctness": "failed" if failed else "passed"},
            )

        with patch("kevolve.transfer.CudaEvaluator") as factory:
            factory.return_value.environment.return_value = {}
            factory.return_value.evaluate.side_effect = evaluate
            report = measure_transfer(ROOT, "sm_90")
            shapes = [call.kwargs["benchmark_shape"] for call in factory.call_args_list]
        return json.loads(json.dumps(report)), calls, shapes

    def test_alternates_and_keeps_each_shape_separate(self):
        report, calls, shapes = self.simulate()
        self.assertTrue(report["complete"])
        self.assertEqual(shapes, [(1024, 4096), (2048, 2048), (1024, 4095)])
        self.assertEqual(len(calls), 39)
        for i, shape in enumerate(shapes):
            case = report["cases"][i]
            self.assertEqual(case["shape"], list(shape))
            self.assertIsNone(case["control"]["score"])
            self.assertEqual(calls[i * 13 + 1:(i + 1) * 13],
                             [BLOCK_ID, VECTOR_ID, VECTOR_ID, BLOCK_ID] * 3)
        # A median of paired ratios can differ from a ratio of medians.
        for pair, b, v in zip(report["cases"][0]["pairs"], [1, 2, 9] * 2, [1, 4, 3] * 2):
            pair["results"]["block"]["score"] = b
            pair["results"]["vector"]["score"] = v
        rows = summarize_transfer(report)
        self.assertEqual([row["median_ratio"] for row in rows], [1, 1.5, 1.5])
        self.assertEqual([row["vector_wins"] for row in rows], [2, 6, 6])

    def test_incomplete_or_mock_data_cannot_be_summarized(self):
        for options, count in (({"bad_control": True}, 1), ({"mock": True}, 2),
                               ({"fail_at": 4}, 4)):
            with self.subTest(options=options):
                report, calls, _ = self.simulate(**options)
                self.assertEqual(len(calls), count)
                self.assertFalse(report["complete"])
                case = report["cases"][0]
                self.assertEqual(sum(len(p["results"]) for p in case["pairs"]), count - 1)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    summarize_transfer(report)


class ModalTransferTests(unittest.TestCase):
    def setUp(self):
        modal = self.modal = Mock()
        modal.is_local.return_value = False
        app = modal.App.return_value
        app.local_entrypoint.return_value = lambda fn: fn
        self.worker = app.function.return_value.return_value
        with patch.dict(sys.modules, {"modal": modal}):
            self.runner = runpy.run_path(str(ROOT / "scripts/modal_transfer.py"))

    def test_validate_gpu_before_starting_a_worker(self):
        with self.assertRaisesRegex(ValueError, "gpu"):
            self.runner["main"](gpu="H200")
        self.worker.with_options.assert_not_called()
        for gpu, request in (("H100", "H100!"), ("B200", "B200")):
            self.worker.with_options.return_value.spawn.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.runner["main"](gpu=gpu.lower())
            self.worker.with_options.assert_called_with(gpu=request)
            self.worker.with_options.return_value.spawn.assert_called_with(gpu)

    def test_resume_saves_incomplete_data_without_a_new_worker(self):
        call = self.modal.FunctionCall.from_id.return_value
        call.object_id = "fc-example"
        call.get.return_value = {"transfer": {"complete": False, "cases": []}}
        with (contextlib.redirect_stdout(io.StringIO()), patch.object(Path, "mkdir"),
              patch.object(Path, "write_text") as write,
              self.assertRaisesRegex(RuntimeError, "Incomplete transfer")):
            self.runner["main"](resume=call.object_id)
        saved = json.loads(write.call_args.args[0])
        self.assertFalse(saved["transfer"]["complete"])
        self.assertEqual(saved["function_call"], call.object_id)
        self.worker.with_options.assert_not_called()
