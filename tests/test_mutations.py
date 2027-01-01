import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.cli import main
from kevolve.models import Candidate
from kevolve.ollama import OllamaSelector
from kevolve.rmsnorm import DEFAULT, RmsnormGenerator, TUNINGS


WORKLOAD = Path(__file__).resolve().parents[1] / "kernels" / "rmsnorm"
BLOCK = (WORKLOAD / "variants" / "block.cu").read_text()
SERIAL = Candidate.from_source((WORKLOAD / "candidate.cu").read_text())


class MutationTests(unittest.TestCase):
    def run_cli(self, *flags):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch("kevolve.evaluator.run_probe", return_value={"available": False}),
        ):
            path = Path(tmp) / "history.json"
            code = main([
                "optimize", str(WORKLOAD), "--generator", "rmsnorm",
                "--history", str(path), *flags,
            ])
            return code, json.loads(path.read_text())

    def test_exhaustive_search_is_reproducible_and_only_changes_tuning(self):
        code, history = self.run_cli("--iterations", "32", "--seed", "17")
        self.assertEqual(code, 0)
        self.assertEqual(history["config"]["mutation"]["seed"], 17)
        attempts = history["attempts"]
        self.assertEqual(len(attempts), 33)
        self.assertEqual(attempts[0]["candidate"], SERIAL.to_dict())
        self.assertEqual(attempts[1]["candidate"]["source"], BLOCK)
        sources = [a["candidate"]["source"] for a in attempts[1:]]
        self.assertEqual(len(set(sources)), 32)
        self.assertEqual(set(sources), {
            BLOCK.replace(DEFAULT.constants(), tuning.constants()) for tuning in TUNINGS
        })
        self.assertEqual(len(history["final_population"]), 5)
        self.assertTrue(all(a["evaluation"]["is_mock"] for a in attempts))
        _, replay = self.run_cli("--iterations", "32", "--seed", "17")
        self.assertEqual(attempts, replay["attempts"])

    def test_block_seed_excludes_itself_and_rejects_excess_budget(self):
        _, history = self.run_cli("--variant", "block", "--iterations", "31")
        self.assertEqual(len({a["candidate"]["candidate_id"] for a in history["attempts"]}), 32)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_cli("--variant", "block", "--iterations", "32")
        with self.assertRaises(ValueError):
            RmsnormGenerator("unexpected template")

    def test_vector_search_exhausts_only_reviewed_variants(self):
        code, history = self.run_cli("--variant", "vector", "--iterations", "31")
        self.assertEqual(code, 0)
        template = (WORKLOAD / "variants/vector.cu").read_text()
        self.assertEqual(
            {item["candidate"]["source"] for item in history["attempts"]},
            {template.replace(DEFAULT.constants(), tuning.constants()) for tuning in TUNINGS},
        )
        self.assertTrue(all(a["evaluation"]["is_mock"] for a in history["attempts"]))

    def test_cuda_compilation_advances_without_creating_scores(self):
        success = subprocess.CompletedProcess([], 0, "", "")
        with (
            patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
            patch("kevolve.evaluator.subprocess.run", return_value=success),
        ):
            code, data = self.run_cli("--backend", "cuda", "--iterations", "4")
        self.assertEqual(code, 0)
        self.assertEqual(data["final_population"], [])
        self.assertEqual(data["config"]["advance_on"], "compiled")
        for i, attempt in enumerate(data["attempts"]):
            self.assertEqual(attempt["candidate"]["generation"], i)
            self.assertIsNone(attempt["evaluation"]["score"])
            self.assertEqual(attempt["status"], "compiled")
            if i:
                previous = data["attempts"][i - 1]["candidate"]
                self.assertEqual(attempt["parent_candidate_id"], previous["candidate_id"])

    def test_compile_failure_does_not_advance_or_stop_remaining_attempts(self):
        ok = subprocess.CompletedProcess([], 0, "", "")
        failed = subprocess.CompletedProcess([], 1, "", "compile failure")
        with (
            patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
            patch("kevolve.evaluator.subprocess.run", side_effect=[ok, failed, ok]),
        ):
            code, data = self.run_cli("--backend", "cuda", "--iterations", "2")
        self.assertEqual(code, 1)
        self.assertEqual([a["status"] for a in data["attempts"]], [
            "compiled", "compile_error", "compiled",
        ])
        self.assertEqual(data["attempts"][2]["parent_candidate_id"], SERIAL.candidate_id)
        self.assertEqual(data["final_population"], [])

    def test_model_selection_changes_the_first_proposal_and_errors_surface(self):
        with patch("kevolve.cli.OllamaSelector", return_value=Mock(side_effect=[1, 999])):
            code, data = self.run_cli("--iterations", "2", "--ollama-model", "test")
        self.assertEqual(code, 1)
        self.assertNotEqual(data["attempts"][1]["candidate"]["source"], BLOCK)
        self.assertEqual(data["attempts"][2]["status"], "mutation_error")
        self.assertEqual(data["config"]["mutation"]["ollama_model"], "test")

    def test_verification_failure_and_model_error_preserve_last_verified_parent(self):
        ok = subprocess.CompletedProcess([], 0, "", "")
        passed = subprocess.CompletedProcess([], 0, "RMSNorm verified\n", "")
        wrong = subprocess.CompletedProcess([], 2, "", "public mismatch at index 0")
        select = Mock(side_effect=[0, 0, TimeoutError("timeout"), 0])
        with (
            patch("kevolve.cli.OllamaSelector", return_value=select),
            patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
            patch("kevolve.evaluator.subprocess.run", side_effect=[
                ok, ok, passed, ok, ok, passed, ok, ok, wrong, ok, ok, passed,
            ]),
        ):
            code, data = self.run_cli(
                "--backend", "cuda", "--verify-rmsnorm", "--iterations", "4",
                "--ollama-model", "test",
            )
        self.assertEqual(code, 1)
        self.assertEqual(data["final_population"], [])
        attempts = data["attempts"]
        self.assertEqual([a["status"] for a in attempts], [
            "verified", "verified", "incorrect", "mutation_error", "verified",
        ])
        for attempt in attempts[2:]:
            self.assertEqual(attempt["parent_candidate_id"], attempts[1]["candidate"]["candidate_id"])
        self.assertIn("mismatch at index 0", select.call_args_list[2].args[0])
        self.assertNotIn("held_out_seed", select.call_args_list[2].args[0])
        self.assertIn('"failed_tuning": {', select.call_args_list[2].args[0])
        self.assertIn("mutation_error", select.call_args_list[3].args[0])
        self.assertIn("timeout", attempts[3]["error"])

    def test_timing_only_excludes_parent_and_failed_compiler_diagnostics(self):
        select = Mock(return_value=0)
        generator = RmsnormGenerator(BLOCK, selector=select, include_compiler=False)
        diagnostic = {"compilation": "nvcc_failed", "stderr": "raw error",
                      "resources": {"kernels": {"rmsnorm_candidate": {"registers": 28}}}}
        generator.generate(SERIAL, iteration=1, feedback={
            **diagnostic, "last_diagnostics": diagnostic,
        })
        prompt = select.call_args.args[0]
        self.assertNotIn("raw error", prompt)
        self.assertNotIn("registers=", prompt)

    def test_held_out_diagnostics_stay_local(self):
        select = Mock(return_value=0)
        generator = RmsnormGenerator(BLOCK, selector=select)
        generator.generate(SERIAL, iteration=1, feedback={
            "held_out_seed": "private-seed",
            "last_diagnostics": {
                "held_out_seed": "private-seed",
                "harness_run": {"stderr": "held-out private-input"},
                "correctness": "failed",
            },
        })
        prompt = select.call_args.args[0]
        self.assertNotIn("private-", prompt)
        self.assertIn('"correctness": "failed"', prompt)

    def test_ollama_replies_are_data_only(self):
        with patch("kevolve.ollama.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            selector = OllamaSelector("example")
            generator = RmsnormGenerator(BLOCK, selector=selector)
            for invalid in [True, -1, 32, "0", "#include <evil>"]:
                response.read.return_value = json.dumps({"response": json.dumps({"choice": invalid})})
                with self.assertRaises(ValueError):
                    generator.generate(SERIAL, iteration=1, feedback={})
            response.read.return_value = json.dumps({"response": '{"choice": 0, "path": "verify.cu"}'})
            with self.assertRaises(ValueError):
                generator.generate(SERIAL, iteration=1, feedback={})
            response.read.return_value = json.dumps({"response": '{"choice": 0}'})
            self.assertEqual(generator.generate(SERIAL, iteration=1, feedback={}), BLOCK)
            connection.assert_called_with("127.0.0.1", 11434, timeout=60)
            request = connection.return_value.request.call_args.args
            self.assertEqual(request[:2], ("POST", "/api/generate"))
            self.assertIn("rmsnorm_candidate", json.loads(request[2])["prompt"])
