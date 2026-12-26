import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kevolve.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_target_arguments_parse(self) -> None:
        args = build_parser().parse_args(
            ["optimize", "kernels/rmsnorm", "--iterations", "30", "--population", "5"]
        )
        self.assertEqual(args.iterations, 30)
        self.assertEqual(args.population, 5)
        self.assertEqual(args.backend, "mock")
        self.assertEqual(args.architecture, "sm_89")

    def test_cuda_backend_is_compile_only(self) -> None:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "optimize",
                        "kernels/rmsnorm",
                        "--backend",
                        "cuda",
                        "--iterations",
                        "1",
                    ]
                )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("compile-only", errors.getvalue())

    def test_cuda_backend_records_missing_nvcc_without_a_score(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        workload = repository / "kernels" / "rmsnorm"
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "cuda.json"
            output = io.StringIO()
            with patch("kevolve.evaluator.shutil.which", return_value=None):
                with contextlib.redirect_stdout(output):
                    status = main(
                        [
                            "optimize",
                            str(workload),
                            "--backend",
                            "cuda",
                            "--iterations",
                            "0",
                            "--history",
                            str(history),
                        ]
                    )

            self.assertEqual(status, 1)
            self.assertIn("CUDA compilation failed", output.getvalue())
            data = json.loads(history.read_text(encoding="utf-8"))
            evaluation = data["attempts"][0]["evaluation"]
            self.assertEqual(evaluation["status"], "compile_error")
            self.assertIsNone(evaluation["score"])
            self.assertFalse(evaluation["is_mock"])
            self.assertEqual(
                evaluation["feedback"]["compilation"], "nvcc_not_found"
            )

    def test_optimize_writes_mock_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workload = root / "rmsnorm"
            workload.mkdir()
            (workload / "candidate.cu").write_text("kernel", encoding="utf-8")
            history = root / "run.json"
            output = io.StringIO()

            with contextlib.redirect_stdout(output):
                status = main(
                    [
                        "optimize",
                        str(workload),
                        "--iterations",
                        "2",
                        "--population",
                        "2",
                        "--history",
                        str(history),
                    ]
                )

            self.assertEqual(status, 0)
            self.assertIn("mock_cost_units (mock)", output.getvalue())
            data = json.loads(history.read_text(encoding="utf-8"))
            self.assertEqual(len(data["attempts"]), 3)
            self.assertTrue(
                all(attempt["evaluation"]["is_mock"] for attempt in data["attempts"])
            )

    def test_repository_attention_scaffold_runs_without_cuda(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        workload = repository / "kernels" / "attention"
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "attention.json"
            output = io.StringIO()

            with contextlib.redirect_stdout(output):
                status = main(
                    [
                        "optimize",
                        str(workload),
                        "--iterations",
                        "1",
                        "--history",
                        str(history),
                    ]
                )

            self.assertEqual(status, 0)
            self.assertIn("(mock)", output.getvalue())
            data = json.loads(history.read_text(encoding="utf-8"))
            self.assertEqual(len(data["attempts"]), 2)
            self.assertTrue(data["attempts"][0]["evaluation"]["is_mock"])


if __name__ == "__main__":
    unittest.main()
