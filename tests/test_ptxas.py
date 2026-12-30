import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from kevolve.cli import main
from kevolve.evaluator import CudaEvaluator
from kevolve.models import Candidate
from kevolve.ptxas import parse_resource_usage, summarize
from kevolve.rmsnorm import _model_feedback


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ptxas"

# Real ptxas output for sm_89. Keys: (toolkit, kernel). Values: registers, smem,
# stack frame, spill stores, spill loads, barriers, cumulative stack.
EXPECTED = {
    ("11.8", "rmsnorm"): (39, 0, 0, 0, 0, None, None),
    ("11.8", "rmsnorm-block"): (40, 36, 0, 0, 0, None, None),
    ("11.8", "spill"): (24, 0, 1328, 1656, 1680, None, None),
    ("12.4", "rmsnorm"): (39, 0, 0, 0, 0, None, None),
    ("12.4", "rmsnorm-block"): (39, 36, 0, 0, 0, None, None),
    ("12.4", "spill"): (24, 0, 1328, 1656, 1680, None, 1328),
    ("12.8", "rmsnorm"): (39, 0, 0, 0, 0, 0, None),
    ("12.8", "rmsnorm-block"): (39, 36, 0, 0, 0, 1, None),
    ("12.8", "spill"): (24, 0, 1328, 1656, 1680, 0, 1328),
    ("13.0", "rmsnorm"): (39, 0, 0, 0, 0, 0, None),
    ("13.0", "rmsnorm-block"): (39, 36, 0, 0, 0, 1, None),
    ("13.0", "attention"): (40, 0, 0, 0, 0, 0, None),
}
FIELDS = (
    "registers", "shared_bytes", "stack_frame_bytes", "spill_store_bytes",
    "spill_load_bytes", "barriers", "cumulative_stack_bytes",
)


def process(code=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class ParserTests(unittest.TestCase):
    def test_real_output_from_four_toolkits(self) -> None:
        for (toolkit, kernel), expected in EXPECTED.items():
            with self.subTest(toolkit=toolkit, kernel=kernel):
                fixture = json.loads((FIXTURES / f"cuda-{toolkit}.json").read_text())
                self.assertIn(f"release {toolkit}", fixture["nvcc"])
                parsed = parse_resource_usage(fixture["outputs"][kernel])
                self.assertEqual(parsed["status"], "parsed")
                (name, usage), = parsed["kernels"].items()
                self.assertEqual(name, f"{kernel.split('-')[0]}_candidate")
                self.assertEqual(usage["architecture"], "sm_89")
                self.assertEqual(tuple(usage[field] for field in FIELDS), expected)
                json.dumps(parsed, allow_nan=False)

    def test_warnings_and_compile_time(self) -> None:
        spill = json.loads((FIXTURES / "cuda-12.8.json").read_text())["outputs"]["spill"]
        parsed = parse_resource_usage(spill)
        self.assertIn("lower bound of 24", parsed["warnings"][0])
        self.assertIsInstance(parsed["compile_ms"], float)
        old = json.loads((FIXTURES / "cuda-11.8.json").read_text())["outputs"]["rmsnorm"]
        self.assertIsNone(parse_resource_usage(old)["compile_ms"])

    def test_missing_output_is_unknown(self) -> None:
        parsed = parse_resource_usage("candidate.cu(3): error: expected a ;\n")
        self.assertEqual((parsed["status"], parsed["kernels"]), ("not_reported", {}))
        self.assertIsNone(summarize(parsed, "rmsnorm_candidate"))
        partial = parse_resource_usage(
            "ptxas info    : Compiling entry function 'k' for 'sm_89'\n"
        )
        self.assertEqual(
            summarize(partial, "k"),
            "registers=? smem=? stack=? spill_stores=? spill_loads=? barriers=?",
        )


class EvaluatorTests(unittest.TestCase):
    def output(self, kernel: str = "rmsnorm-block") -> str:
        return json.loads((FIXTURES / "cuda-12.8.json").read_text())["outputs"][kernel]

    def test_compile_records_resources_and_model_summary(self) -> None:
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return process(stderr=self.output())

        result = CudaEvaluator(nvcc="nvcc", runner=runner).evaluate(
            Candidate.from_source("kernel")
        )
        self.assertIn("--resource-usage", calls[0])
        self.assertEqual(len(calls), 1)
        usage = result.feedback["resources"]["kernels"]["rmsnorm_candidate"]
        self.assertEqual((usage["registers"], usage["shared_bytes"]), (39, 36))
        self.assertNotIn("artifacts", result.feedback)
        summary = _model_feedback(result.feedback)["resources"]
        self.assertEqual(
            summary,
            "registers=39 smem=36B stack=0B spill_stores=0B spill_loads=0B barriers=1",
        )

    def test_artifacts_are_keyed_by_candidate_and_kept_for_failures(self) -> None:
        def runner(command, **kwargs):
            if "--ptx" in command:
                (kwargs["cwd"] / "candidate.ptx").write_text(".visible .entry k()\n")
                return process()
            if "bad" in (kwargs["cwd"] / "candidate.cu").read_text():
                return process(1, stderr="candidate.cu(1): error: bad\n")
            return process(stderr=self.output())

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "artifacts"
            evaluator = CudaEvaluator(nvcc="nvcc", runner=runner, artifact_dir=directory)
            good = Candidate.from_source("good kernel")
            bad = Candidate.from_source("bad kernel")
            saved = evaluator.evaluate(good).feedback["artifacts"]
            failed = evaluator.evaluate(bad).feedback["artifacts"]
            self.assertEqual(saved["ptx"], f"{good.candidate_id}.sm_89.ptx")
            self.assertEqual(
                (directory / saved["ptx"]).read_text(), ".visible .entry k()\n"
            )
            self.assertEqual(len(saved["ptx_sha256"]), 64)
            self.assertIn("Used 39 registers", (directory / saved["compiler_log"]).read_text())
            self.assertEqual(failed, {"compiler_log": f"{bad.candidate_id}.sm_89.compiler.txt"})
            self.assertIn("error: bad", (directory / failed["compiler_log"]).read_text())

    def test_ptx_failure_is_recorded_without_failing_the_candidate(self) -> None:
        def runner(command, **kwargs):
            return process(2) if "--ptx" in command else process(stderr=self.output())

        with tempfile.TemporaryDirectory() as tmp:
            result = CudaEvaluator(
                nvcc="nvcc", runner=runner, artifact_dir=Path(tmp)
            ).evaluate(Candidate.from_source("kernel"))
        self.assertEqual(result.status.value, "compiled")
        self.assertEqual(result.feedback["artifacts"]["ptx_error"], "nvcc --ptx exited with 2")


    def test_artifacts_require_cuda_backend(self) -> None:
        errors = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(errors):
            main(["optimize", "kernels/rmsnorm", "--iterations", "0", "--artifacts", "x"])
        self.assertIn("--artifacts requires --backend cuda", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
