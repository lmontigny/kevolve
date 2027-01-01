"""Check the optional cloud entrypoint without importing Modal or using a GPU."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch


class ModalCompareTests(unittest.TestCase):
    def setUp(self):
        modal = self.modal = Mock()
        modal.is_local.return_value = False
        modal.App.return_value.local_entrypoint.return_value = lambda fn: fn
        self.worker = modal.App.return_value.function.return_value.return_value
        self.worker.with_options.return_value = self.worker
        script = Path(__file__).resolve().parents[1] / "scripts/modal_compare.py"
        with patch.dict(sys.modules, {"modal": modal}):
            self.runner = runpy.run_path(str(script))

    def test_preflight_never_spawns_a_comparison(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.runner["main"](prepare_only=True)
        self.worker.remote.assert_called_once_with()
        self.worker.spawn.assert_not_called()

    def test_resume_preserves_partial_data_without_relaunching(self):
        call = self.modal.FunctionCall.from_id.return_value
        call.object_id = "fc-example"
        call.get.return_value = {
            "selector": {"digest": self.runner["DIGEST"]},
            "comparison": {"complete": False, "pairs": []},
        }
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(Path, "mkdir"),
            patch.object(Path, "write_text") as write,
            self.assertRaisesRegex(RuntimeError, "Incomplete comparison"),
        ):
            self.runner["main"](resume="fc-example")
        saved = json.loads(write.call_args.args[0])
        self.assertFalse(saved["comparison"]["complete"])
        self.assertEqual(saved["function_call"], "fc-example")
        self.modal.FunctionCall.from_id.assert_called_once_with("fc-example")
        self.worker.spawn.assert_not_called()

    def test_mismatched_selector_cannot_be_reported(self):
        self.worker.spawn.return_value.get.return_value = {"selector": {"digest": "other"}}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "pinned"):
            self.runner["main"]()

    def test_legacy_replay_flag_reaches_the_worker(self):
        self.worker.spawn.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.runner["main"](three_way=True, vectorized=True, legacy_order=True)
        self.worker.spawn.assert_called_once_with(True, True, True, "H100")

    def test_device_request_matches_worker_check(self):
        for gpu, target in (("H100", "H100!"), ("B200", "B200")):
            with self.subTest(gpu=gpu):
                self.worker.spawn.side_effect = RuntimeError("offline")
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    self.runner["main"](gpu=gpu.lower())
                self.worker.with_options.assert_called_with(gpu=target)
                self.worker.spawn.assert_called_with(False, False, False, gpu)
        with self.assertRaisesRegex(ValueError, "gpu"):
            self.runner["main"](gpu="H200")
        self.assertEqual(self.worker.spawn.call_count, 2)

    def test_summary_uses_fresh_timings(self):
        trial = {"best_id": "test", "best_ms": 1, "baseline_repeat_ms": 2}
        pairs = [
            {"seed": i, "trials": {key: dict(trial, winner_repeat_ms=i + 2)
                                   for key in ("seeded", "model")}}
            for i in range(2)
        ]
        call = self.worker.spawn.return_value
        call.object_id = "fc-example"
        call.get.return_value = {
            "selector": {"digest": self.runner["DIGEST"]},
            "comparison": {"complete": True, "pairs": pairs},
        }
        with (
            contextlib.redirect_stdout(io.StringIO()) as log,
            patch.object(Path, "mkdir"),
            patch.object(Path, "write_text"),
        ):
            self.runner["main"]()
        self.assertIn("model confirmed median 2500.000 us", log.getvalue())
        self.assertIn("seeded confirmed median 2500.000 us", log.getvalue())
        # Median of the per-seed ratios (2/2 and 2/3), not a ratio of medians.
        self.assertIn("median baseline/winner 0.833x", log.getvalue())

    def test_three_way_report_summarizes_each_policy(self):
        trial = {"best_id": "test", "best_ms": 1, "baseline_repeat_ms": 2,
                 "winner_repeat_ms": 3}
        policies = ("seeded", "timing", "compiler")
        group = {"seed": 0, "trials": dict.fromkeys(policies, trial)}
        call = self.worker.spawn.return_value
        call.object_id = "fc-example"
        call.get.return_value = {
            "selector": {"digest": self.runner["DIGEST"]},
            "comparison": {"complete": True, "groups": [group]},
        }
        with (contextlib.redirect_stdout(io.StringIO()) as log,
              patch.object(Path, "mkdir"), patch.object(Path, "write_text")):
            self.runner["main"](three_way=True)
        self.worker.spawn.assert_called_once_with(True, False, False, "H100")
        for policy in policies:
            self.assertIn(f"{policy} confirmed median 3000.000 us", log.getvalue())
