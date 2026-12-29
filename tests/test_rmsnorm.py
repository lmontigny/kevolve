import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.cli import main
from kevolve.evaluator import CudaEvaluator
from kevolve.models import Candidate, EvaluationResult, EvaluationStatus


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "src" / "kevolve" / "harness"


def process(
    code: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout, stderr)


class RmsnormTests(unittest.TestCase):
    def test_cli_selects_device_source_without_changing_the_checker(self) -> None:
        workload = ROOT / "kernels" / "rmsnorm"
        for flags, source in [
            ([], workload / "candidate.cu"),
            (["--variant", "block"], workload / "variants" / "block.cu"),
        ]:
            runner = Mock(side_effect=[
                process(), process(), process(stdout="RMSNorm verified\n")
            ])
            with (
                self.subTest(source=source),
                tempfile.TemporaryDirectory() as tmp,
                patch("kevolve.evaluator.run_probe", return_value={"available": False}),
                patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
                patch("kevolve.evaluator.subprocess.run", runner),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                history = Path(tmp) / "history.json"
                code = main([
                    "optimize", str(workload), *flags, "--backend", "cuda",
                    "--iterations", "0", "--verify-rmsnorm", "--history", str(history),
                ])
                self.assertEqual(code, 0)
                attempt = json.loads(history.read_text())["attempts"][0]
                self.assertEqual(attempt["candidate"]["source"], source.read_text())
                self.assertIsNone(attempt["evaluation"]["score"])
                self.assertIn(str(HARNESS / "verify.cu"), runner.call_args_list[1].args[0])

    def test_variant_rejects_paths_and_never_falls_back_to_baseline(self) -> None:
        workload = ROOT / "kernels" / "rmsnorm"
        for variant, message in [
            ("../candidate", "single identifier"),
            ("/tmp/other", "single identifier"),
            ("missing", "missing initial candidate"),
        ]:
            errors = io.StringIO()
            with self.subTest(variant=variant), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit):
                    main(["optimize", str(workload), "--variant", variant])
                self.assertIn(message, errors.getvalue())

    def evaluate(self, runner: Mock) -> EvaluationResult:
        evaluator = CudaEvaluator(nvcc="nvcc", verify_rmsnorm=True, runner=runner)
        return evaluator.evaluate(Candidate.from_source("kernel"))

    @unittest.skipUnless(shutil.which("c++"), "requires a C++17 host compiler")
    def test_cpu_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            subprocess.run(
                [
                    "c++", "-std=c++17", "-I", HARNESS,
                    ROOT / "tests" / "rmsnorm_reference.cpp", "-o", binary,
                ],
                check=True,
            )
            subprocess.run([binary], check=True)

    def test_verification_uses_only_packaged_host_source_and_never_scores(self) -> None:
        runner = Mock(
            side_effect=[process(), process(), process(stdout="RMSNorm verified\n")]
        )
        with tempfile.TemporaryDirectory() as tmp:
            workload = Path(tmp) / "rmsnorm"
            workload.mkdir()
            (workload / "candidate.cu").write_text("int main() { return 0; }")
            (workload / "harness").mkdir()
            (workload / "harness" / "verify.cu").write_text("#error untrusted")
            history = workload / "history.json"
            with (
                patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
                patch("kevolve.evaluator.subprocess.run", runner),
                patch("kevolve.evaluator.run_probe", return_value={"available": False}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = main([
                    "optimize", str(workload), "--backend", "cuda", "--iterations", "0",
                    "--verify-rmsnorm", "--history", str(history),
                ])
            data = json.loads(history.read_text())
        self.assertEqual(code, 0)
        compile_call, build, run = runner.call_args_list
        self.assertIn("--cubin", compile_call.args[0])
        self.assertIn(str(HARNESS / "verify.cu"), build.args[0])
        self.assertNotIn("candidate.cu", build.args[0])
        seed = data["attempts"][0]["evaluation"]["feedback"]["held_out_seed"]
        self.assertEqual(run.args[0], ["./verify", seed])
        self.assertTrue(seed.isdecimal())
        self.assertEqual(run.kwargs["cwd"], compile_call.kwargs["cwd"])
        self.assertFalse(run.kwargs["cwd"].exists())
        evaluation = data["attempts"][0]["evaluation"]
        self.assertEqual(evaluation["status"], "verified")
        self.assertEqual(evaluation["feedback"]["correctness"], "passed")
        self.assertEqual(evaluation["feedback"]["benchmark"], "not_run")
        self.assertIsNone(evaluation["score"])
        self.assertEqual(data["final_population"], [])

    def test_held_out_seed_is_stable_per_run_seed_and_candidate(self) -> None:
        def seed(run_seed: int, source: str) -> str:
            runner = Mock(
                side_effect=[process(), process(), process(stdout="RMSNorm verified\n")]
            )
            evaluator = CudaEvaluator(
                nvcc="nvcc", verify_rmsnorm=True, seed=run_seed, runner=runner
            )
            result = evaluator.evaluate(Candidate.from_source(source))
            arguments = runner.call_args_list[2].args[0]
            self.assertEqual(arguments, ["./verify", result.feedback["held_out_seed"]])
            self.assertNotIn(arguments[1], source)
            self.assertLess(int(arguments[1]), 2**64)
            return arguments[1]

        self.assertEqual(seed(0, "kernel"), seed(0, "kernel"))
        self.assertNotEqual(seed(0, "kernel"), seed(1, "kernel"))
        self.assertNotEqual(seed(0, "kernel"), seed(0, "kernel2"))

    def test_harness_failures(self) -> None:
        for failure in (
            process(1), process(0), OSError("missing checker"),
            subprocess.TimeoutExpired("verify", 1, stderr=b"partial"),
        ):
            with self.subTest(failure=failure):
                runner = Mock(side_effect=[process(), process(), failure])
                result = self.evaluate(runner)
                self.assertEqual(result.status, EvaluationStatus.RUNTIME_ERROR)
                self.assertEqual(result.feedback["correctness"], "error")
                self.assertIn("harness_run", result.feedback)
                self.assertIsNone(result.score)

    def test_mismatch_retains_diagnostics(self) -> None:
        runner = Mock(
            side_effect=[process(), process(), process(2, stderr="index 7: got nan")]
        )
        result = self.evaluate(runner)
        self.assertEqual(result.status, EvaluationStatus.INCORRECT)
        self.assertEqual(result.feedback["correctness"], "failed")
        self.assertIn("got nan", result.feedback["harness_run"]["stderr"])
        self.assertIsNone(result.score)

    def test_build_failure_stops_before_launch(self) -> None:
        for calls, status in (
            ([process(1)], EvaluationStatus.COMPILE_ERROR),
            ([process(), process(2)], EvaluationStatus.RUNTIME_ERROR),
        ):
            runner = Mock(side_effect=calls)
            result = self.evaluate(runner)
            self.assertEqual(result.status, status)
            self.assertEqual(result.feedback["correctness"], "not_run")
            self.assertEqual(runner.call_count, len(calls))

    def test_verification_rejects_mock_and_other_workloads(self) -> None:
        for workload, backend in (("attention", "cuda"), ("rmsnorm", "mock")):
            errors = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(errors):
                main([
                    "optimize", workload, "--backend", backend,
                    "--iterations", "0", "--verify-rmsnorm",
                ])
            self.assertIn("--verify-rmsnorm requires", errors.getvalue())
