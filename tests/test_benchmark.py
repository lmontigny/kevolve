"""Synthetic process responses for the CUDA timing protocol. No measurements."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.benchmark import parse_rmsnorm_timing
from kevolve.cli import main
from kevolve.evaluator import CudaEvaluator
from kevolve.models import Candidate, EvaluationStatus


def receipt(**changes) -> str:
    fields = {
        "rows": 1024, "width": 4096, "warmups": 100, "warmup_ms": 501,
        "architecture": "sm_75", "launches_per_sample": 10,
        "driver_api": 12040, "cuda_headers": 12040,
        "samples_ms": list(range(11, 0, -1)),
    }
    return "RMSNorm verified\nSynthetic test device\n" + json.dumps({**fields, **changes}) + "\n"


def process(stdout="", code=0):
    return subprocess.CompletedProcess([], code, stdout, "")


class BenchmarkTests(unittest.TestCase):
    def test_invalid_timing_cannot_score(self):
        for output in [
            "", "RMSNorm verified\n", receipt() + "extra output", receipt(rows=1),
            receipt(warmup_ms=499), receipt(warmups=0), receipt(launches_per_sample=1),
            receipt(architecture="sm_89"), receipt(driver_api=None), receipt(samples_ms=[1]),
            *(receipt(samples_ms=[1] * 10 + [x]) for x in (0, -1, True, None, float("nan"), float("inf"))),
        ]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_rmsnorm_timing(output, "sm_75")

    def test_fixed_shape_must_match_the_trusted_request(self):
        for shape in ((2048, 2048), (1024, 4095)):
            with self.subTest(shape=shape):
                rows, width = shape
                runner = Mock(side_effect=[
                    process(), process(), process(receipt(rows=rows, width=width)),
                    process(), process(), process(receipt()),
                ])
                evaluator = CudaEvaluator(
                    nvcc="nvcc", architecture="sm_75", benchmark_rmsnorm=True,
                    benchmark_shape=shape, runner=runner, probe=lambda _: {"available": False},
                )
                self.assertEqual(evaluator.environment()["benchmark_shape"], list(shape))
                candidate = Candidate.from_source("device code")
                result = evaluator.evaluate(candidate)
                self.assertEqual(result.score, 6)
                self.assertEqual(runner.call_args.args[0][-1], f"--benchmark-{rows}x{width}")
                mismatch = evaluator.evaluate(candidate)
                self.assertIsNone(mismatch.score)
                self.assertEqual(mismatch.status, EvaluationStatus.RUNTIME_ERROR)
                self.assertEqual(mismatch.feedback["benchmark"], "error")

    def test_only_fixed_timing_shapes_are_allowed(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            CudaEvaluator(benchmark_shape=(2048, 2048))
        for shape in ((1, 1), (1024, 4097), (2048.0, 2048)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                CudaEvaluator(benchmark_rmsnorm=True, benchmark_shape=shape)
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                parse_rmsnorm_timing(receipt(rows=shape[0], width=shape[1]), "sm_75", shape)

    def test_only_valid_measurements_create_scored_entries(self):
        for response, expected in [
            (process(receipt()), EvaluationStatus.SUCCESS),
            (process("RMSNorm verified\n"), EvaluationStatus.RUNTIME_ERROR),
            (process(receipt(), 2), EvaluationStatus.INCORRECT),
            (process(receipt(), 1), EvaluationStatus.RUNTIME_ERROR),
        ]:
            with self.subTest(status=expected):
                runner = Mock(side_effect=[process(), process(), response])
                evaluator = CudaEvaluator(
                    nvcc="nvcc", architecture="sm_75", benchmark_rmsnorm=True, runner=runner,
                )
                result = evaluator.evaluate(Candidate.from_source("device code"))
                self.assertEqual(result.status, expected)
                self.assertEqual(runner.call_args.args[0][-1], "--benchmark")
                if expected is EvaluationStatus.SUCCESS:
                    self.assertEqual(result.score, 6)
                    self.assertEqual(result.metric, "rmsnorm_median_ms")
                    self.assertEqual(result.feedback["timing"]["min_ms"], 1)
                    self.assertEqual(result.feedback["timing"]["max_ms"], 11)
                    self.assertEqual(result.feedback["correctness"], "passed")
                else:
                    self.assertIsNone(result.score)
                    self.assertNotIn("timing", result.feedback)

    def test_measured_runs_rank_only_successful_kernels_and_record_every_attempt(self):
        workload = Path(__file__).resolve().parents[1] / "kernels/rmsnorm"
        jobs = []
        for score in [4, None, 2, 3]:
            response = process(code=2) if score is None else process(receipt(samples_ms=[score] * 11))
            jobs.extend([process(), process(), response])
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
            patch("kevolve.evaluator.run_probe", return_value={"available": False}),
            patch("kevolve.evaluator.subprocess.run", side_effect=jobs),
            contextlib.redirect_stdout(output),
        ):
            path = Path(tmp) / "measured.json"
            result = main([
                "optimize", str(workload), "--generator", "rmsnorm",
                "--backend", "cuda", "--benchmark-rmsnorm", "--architecture", "sm_75",
                "--iterations", "3", "--population", "2", "--history", str(path),
            ])
            history = json.loads(path.read_text())
        self.assertEqual(result, 1)
        self.assertEqual(len(history["attempts"]), 4)
        self.assertEqual(history["attempts"][1]["status"], "incorrect")
        self.assertEqual([entry["result"]["score"] for entry in history["final_population"]], [2, 3])
        self.assertTrue(history["environment"]["evaluator"]["benchmark_rmsnorm"])
        self.assertNotIn("advance_on", history["config"])
        self.assertNotIn("(mock)", output.getvalue())

    def test_invalid_workloads_and_mock_benchmark_are_rejected(self):
        for workload, backend in [("attention", "cuda"), ("rmsnorm", "mock")]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["optimize", workload, "--backend", backend, "--iterations", "0",
                      "--benchmark-rmsnorm"])
