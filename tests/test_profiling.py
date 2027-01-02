"""Offline checks for trusted controls, profiler failures and synthetic events."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

from kevolve.models import Candidate
from kevolve.profiling import METRICS, WIDE_CONTROLS, controls, counters, launches, summarize
from kevolve.transfer import BLOCK_ID, VECTOR_ID


ROOT = Path(__file__).resolve().parents[1]


class ProfileTests(unittest.TestCase):
    def test_control_sources_and_fallback_are_fixed(self):
        code = controls(ROOT)
        ids = {k: Candidate.from_source(v).candidate_id for k, v in code.items()}
        self.assertEqual(ids, {
            "block": BLOCK_ID, "restrict": "c1bdf73ee05c7a5f",
            "block512": "8acc093178cf3181", "restrict512": "cd62bab25ab355f9",
            "fixed": "70de3dd50e6810d8", "fixed_restrict": "b01b944aa9c88b39",
            "vector_down": VECTOR_ID, "vector_xor": "4734ae53d8d8266a",
            "vector_full": "7477d4d2cb50afb6",
        })
        for plain, restricted in (("block", "restrict"), ("fixed", "fixed_restrict"),
                                  ("block512", "restrict512")):
            self.assertEqual(code[restricted].replace("__restrict__ ", ""), code[plain])
        self.assertIn("normalize_row(input, weight, output, rows, width, epsilon)", code["fixed"])
        self.assertEqual(code["vector_xor"].replace("kAccumulators = 1", "kAccumulators = 4"),
                         code["vector_full"])

    def test_only_named_wide_controls_use_sixteen_warps(self):
        for name, source in controls(ROOT).items():
            self.assertEqual(name in WIDE_CONTROLS, "constexpr int kWarps = 16;" in source)
        with patch.dict(sys.modules, {"torch": Mock(), "cupy": MagicMock(), "numpy": Mock()}):
            worker = runpy.run_path(str(ROOT / "scripts/rmsnorm_library.py"))
        kernel, x = Mock(), Mock()
        x.shape = (1024, 4096)
        worker["bind"](kernel, x, Mock(), 1e-5, Mock())()
        self.assertEqual(kernel.call_args.args[:2], ((1024,), (256,)))
        worker["bind"](kernel, x, Mock(), 1e-5, Mock(), threads=512)()
        self.assertEqual(kernel.call_args.args[:2], ((1024,), (512,)))

    def test_trace_keeps_launch_data_out_of_the_score(self):
        args = {"block": [32, 1, 1], "registers per thread": 16, "stream": 2}
        trace = {"traceEvents": [
            {"cat": "cpu_op", "name": "dispatch"},
            {"cat": "kernel", "name": "test", "args": args, "dur": 999},
        ]}
        self.assertEqual(launches(trace), [
            {"name": "test", "block": [32, 1, 1], "registers per thread": 16},
        ])

    def test_counters_require_success_and_every_requested_metric(self):
        raw = ('"ID","Kernel Name",' + ','.join(METRICS) + '\n'
               '"","",bytes,bytes,sectors,inst,%,%\n'
               '"0","test","1,024",0,123,456,12.5,0.2\n')
        parsed = counters(raw, 0, ["block"])
        self.assertEqual(counters(raw, 0, ["block", "compiled"])["status"], "unavailable")
        self.assertEqual(parsed["status"], "collected")
        self.assertEqual(parsed["rows"][0]["metrics"][METRICS[0]], 1024)
        for text, code in [(raw, 1), ("", 0), ("==ERROR== ERR_NVGPUCTRPERM\n" + raw, 0),
                           (raw.replace("123", "n/a"), 0), (raw.replace("123", "nan"), 0)]:
            with self.subTest(code=code, text=text):
                result = counters(text, code, ["block"])
                self.assertEqual(result["status"], "unavailable")
                self.assertNotIn("rows", result)
                self.assertEqual(result["raw"], text)

    def test_incomplete_or_corrupt_timings_do_not_rank(self):
        names = ["first", "second"]
        repeats = [{key: {"warmup_ms": 501, "samples_ms": [i] * 11, "median_ms": i}
                    for key in (names if i % 2 else names[::-1])} for i in range(1, 7)]
        self.assertEqual(summarize(repeats, names)["first"]["median_ms"], 3.5)
        for wrong in (repeats[:5], repeats[::-1]):
            with self.assertRaises(ValueError):
                summarize(wrong, names)
        repeats[0]["first"]["median_ms"] = 0.1
        with self.assertRaises(ValueError):
            summarize(repeats, names)

    def test_resume_keeps_failures_without_allocating_a_gpu(self):
        modal = Mock()
        modal.is_local.return_value = False
        app = modal.App.return_value
        app.local_entrypoint.return_value = lambda fn: fn
        with patch.dict(sys.modules, {"modal": modal}):
            runner = runpy.run_path(str(ROOT / "scripts/modal_profile.py"))
        call = modal.FunctionCall.from_id.return_value
        call.object_id = "fc-example"
        call.get.return_value = {"study": "rmsnorm_profile", "complete": False, "stage": "verify"}
        with (contextlib.redirect_stdout(io.StringIO()), patch.object(Path, "mkdir"),
              patch.object(Path, "write_text") as write, self.assertRaisesRegex(RuntimeError, "verify")):
            runner["main"](resume=call.object_id)
        self.assertFalse(json.loads(write.call_args.args[0])["complete"])
        with self.assertRaisesRegex(ValueError, "gpu"):
            runner["main"](gpu="H200")
        app.function.return_value.return_value.with_options.assert_not_called()
