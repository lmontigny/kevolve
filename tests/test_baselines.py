"""Offline baseline checks. All example latencies below are synthetic."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.baselines import historical_choices, proposal_sets, select, sources, summarize
from kevolve.benchmark import RMSNORM_SHAPES
from kevolve.comparison import balanced_order
from kevolve.rmsnorm import TUNINGS
from kevolve.transfer import BLOCK_ID, VECTOR_ID


ROOT = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.ids = list(sources(ROOT))[1:]

    @unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
    def test_fixture_export_matches_reference_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "fixtures"
            subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(ROOT / "src/kevolve/harness"),
                            str(ROOT / "scripts/rmsnorm_fixtures.cpp"), "-o", str(executable)],
                           check=True)
            with tempfile.TemporaryFile() as output:
                subprocess.run([str(executable)], stdout=output, check=True)
                size = output.tell()
                output.seek(0)
                shapes = []
                for index in range(12):
                    rows, width, eps = struct.unpack("=iif", output.read(12))
                    shapes.append((rows, width))
                    if index >= 9:
                        self.assertAlmostEqual(eps, 1e-5)
                    output.seek(rows * width * 12 + width * 4, 1)
                self.assertEqual(output.tell(), size)
                self.assertEqual(shapes[:5], [(1, 1), (2, 31), (3, 32), (5, 257), (4, 4096)])
                self.assertEqual(tuple(shapes[9:]), RMSNORM_SHAPES)

    def test_only_reviewed_sources_can_enter_library_worker(self):
        self.assertIn(VECTOR_ID, self.ids)
        self.assertNotIn(BLOCK_ID, self.ids)
        self.assertEqual(len(self.ids), 32)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "kernels/rmsnorm/variants"
            directory.mkdir(parents=True)
            for name in ("block.cu", "vector.cu"):
                (directory / name).write_text("changed source")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                sources(Path(tmp))

    def test_import_only_source_ids_from_matching_balanced_runs(self):
        attempts = [{"candidate": {"candidate_id": key, "source": "never sent"}}
                    for key in [BLOCK_ID, *self.ids[:4]]]
        trial = {"history": {"attempts": attempts}}
        comparison = {
            "proposal_template": "vector", "proposal_order": "balanced", "initial_id": BLOCK_ID,
            "version": 3, "complete": True, "groups": [{"seed": i, "trials": {"timing": trial, "compiler": trial}}
                                         for i in range(6)],
        }
        report = {"requested_gpu": "B200", "comparison": comparison}
        result = historical_choices(report, "B200")
        self.assertEqual(result["timing"], [self.ids[:4]] * 6)
        self.assertNotIn("never sent", json.dumps(result))
        with self.assertRaises(ValueError):
            historical_choices(report, "H100")
        attempts[2]["candidate"]["candidate_id"] = "source text"
        with self.assertRaises(ValueError):
            historical_choices(report, "B200")
        comparison["complete"] = False
        with self.assertRaises(ValueError):
            historical_choices(report, "B200")

    def test_four_choices_per_seed_and_restore_sampling_state(self):
        space = Mock()
        space.list = [(i,) for i in range(32)]
        space.get_random_sample.return_value = space.list[:4]
        module, np = Mock(), Mock()
        module.Searchspace.return_value = space
        with patch.dict(sys.modules, {"kernel_tuner.searchspace": module, "numpy": np}):
            policies = proposal_sets(self.ids, {})
            for seed in range(6):
                expected = [self.ids[TUNINGS.index(t)] for t in balanced_order(seed, vectorized=True)[:4]]
                self.assertEqual(policies["seeded"][seed], expected)
            self.assertEqual(policies["kernel_tuner"], [self.ids[:4]] * 6)
            np.random.set_state.assert_called_once_with(np.random.get_state.return_value)
            for invalid in ([self.ids[:3]], [[BLOCK_ID, *self.ids[:3]]] * 6):
                with self.assertRaises(ValueError):
                    proposal_sets(self.ids, {"timing": invalid})

    def test_selection_and_repeat_scores_are_separate(self):
        scores = {key: i + 1 for i, key in enumerate(self.ids)}
        scores[BLOCK_ID] = 4
        winners = select(scores, {"test": [self.ids[5:9], self.ids[:4]]})
        self.assertEqual(winners, {"grid": [self.ids[0]], "test": [BLOCK_ID, self.ids[0]]})
        with self.assertRaises(ValueError):
            select({BLOCK_ID: 1}, {})
        case = {"shape": [1, 1], "complete": False, "winners": winners, "repeats": [
            {BLOCK_ID: {"median_ms": 8}, self.ids[0]: {"median_ms": v}} for v in (9, 11, 12, 14)
        ]}
        with self.assertRaises(ValueError):
            summarize(case)
        case["complete"] = True
        self.assertEqual(summarize(case)["policy_ms"], {"grid": 11.5, "test": 9.75})

    def test_invalid_sweep_cannot_produce_a_winner(self):
        for value in (float("nan"), 0, float("inf")):
            scores = {key: 1 for key in self.ids}
            scores[BLOCK_ID] = value
            with self.assertRaises(ValueError):
                select(scores, {})

    def test_graph_measurement_excludes_warmup_and_requires_a_final_check(self):
        torch, graph, output, expected = Mock(), Mock(), Mock(), Mock()
        torch.testing.assert_close = Mock()
        output.shape = expected.shape
        output.dtype = torch.float32
        with patch.dict(sys.modules, {"torch": torch, "cupy": Mock(), "numpy": Mock()}):
            worker = runpy.run_path(str(ROOT / "scripts/rmsnorm_library.py"))
        start, stop = Mock(), Mock()
        torch.cuda.Event.side_effect = [start, stop, start, stop]
        start.elapsed_time.side_effect = [499, 501] + [10] * 11 + [501] + [10] * 11
        result = worker["time_graph"](graph, output, expected)
        self.assertEqual(graph.replay.call_count, 13)
        self.assertEqual(output.fill_.call_count, 11)
        self.assertEqual(result["median_ms"], 1)
        self.assertEqual(result["warmups"], 20)
        self.assertEqual(result["warmup_ms"], 501)
        torch.testing.assert_close.side_effect = AssertionError("incorrect")
        with self.assertRaisesRegex(AssertionError, "incorrect"):
            worker["time_graph"](graph, output, expected)

    def test_partial_report_is_saved_and_resume_does_not_allocate_gpu(self):
        modal = Mock()
        modal.is_local.return_value = False
        app = modal.App.return_value
        app.local_entrypoint.return_value = lambda fn: fn
        with patch.dict(sys.modules, {"modal": modal}):
            runner = runpy.run_path(str(ROOT / "scripts/modal_baselines.py"))
        call = modal.FunctionCall.from_id.return_value
        call.object_id = "fc-example"
        call.get.return_value = {"study": "rmsnorm_graph", "stage": "screen", "complete": False}
        with (contextlib.redirect_stdout(io.StringIO()), patch.object(Path, "mkdir"),
              patch.object(Path, "write_text") as write, self.assertRaisesRegex(RuntimeError, "screen")):
            runner["main"](resume=call.object_id)
        self.assertFalse(json.loads(write.call_args.args[0])["complete"])
        with self.assertRaisesRegex(ValueError, "gpu"):
            runner["main"](gpu="H200")
        app.function.return_value.return_value.with_options.assert_not_called()
