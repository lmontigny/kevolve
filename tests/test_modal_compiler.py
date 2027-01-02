"""Exercise the compiler replay offline, without Modal, CUDA or a GPU."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from kevolve.models import Candidate


ROOT = Path(__file__).resolve().parents[1]


class CompilerReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.modal = Mock()
        self.modal.is_local.return_value = False
        self.modal.App.return_value.local_entrypoint.return_value = lambda fn: fn
        with patch.dict(sys.modules, {"modal": self.modal}):
            self.script = runpy.run_path(str(ROOT / "scripts/modal_compiler.py"))
        self.template = (ROOT / "kernels/rmsnorm/variants/block.cu").read_text()
        self.sources = self.script["sources"](self.template)

    def test_replay_is_pinned_to_the_measured_sources(self) -> None:
        ids = [Candidate.from_source(s).candidate_id for s in self.sources]
        self.assertEqual(ids, ["fd97b2cba14c4197", "66fa4af6a74bc562"])
        with self.assertRaisesRegex(ValueError, "source IDs"):
            self.script["sources"](self.template + "// changed\n")

    def test_compile_only_diff_uses_each_candidates_own_cubin(self) -> None:
        def run(command, *, cwd, **kwargs):
            path = Path(cwd)
            if "--cubin" in command:
                self.assertIn("--gpu-architecture=sm_90", command)
                source = (path / "candidate.cu").read_text()
                (path / "candidate.cubin").write_text(Candidate.from_source(source).candidate_id)
                return subprocess.CompletedProcess(command, 0, "", (
                    "ptxas info : Compiling entry function 'rmsnorm_candidate' for 'sm_90'\n"
                    "ptxas info : Used 28 registers, 36 bytes smem\n"
                ))
            if "--ptx" in command:
                (path / "candidate.ptx").write_text(".visible .entry rmsnorm_candidate(\n")
                return subprocess.CompletedProcess(command, 0, "", "")
            self.assertEqual(command, ["cuobjdump", "--dump-sass", "candidate.cubin"])
            body = (path / "candidate.cubin").read_text()
            return subprocess.CompletedProcess(command, 0, "Function : rmsnorm_candidate\n" + body, "")

        attempts = []
        with patch("shutil.which", return_value="nvcc"), patch("subprocess.run", run):
            for source in self.sources:
                with tempfile.TemporaryDirectory() as tmp:
                    attempts.append(self.script["inspect_kernel"](source, Path(tmp)))
        result = self.script["compare"](attempts)
        self.assertTrue(result["complete"])
        self.assertEqual(result["diffs"]["ptx"], "")
        self.assertIn("+66fa4af6a74bc562", result["diffs"]["sass"])
        self.assertTrue(all(item["score"] is None for item in attempts))
        with self.assertRaises(ValueError):
            self.script["compare"](attempts[::-1])
        attempts[1].pop("sass")
        self.assertEqual(self.script["compare"](attempts), {"complete": False})

    def test_ptx_failure_preserves_diagnostics_and_disassembly(self) -> None:
        def run(command, *, cwd, **kwargs):
            if "--cubin" in command:
                (Path(cwd) / "candidate.cubin").write_bytes(b"fixture")
                return subprocess.CompletedProcess(command, 0, "", "")
            if "--ptx" in command:
                return subprocess.CompletedProcess(command, 1, "", "error")
            return subprocess.CompletedProcess(command, 0, "sass text", "")

        with (patch("shutil.which", return_value="nvcc"), patch("subprocess.run", run),
              tempfile.TemporaryDirectory() as tmp):
            result = self.script["inspect_kernel"](self.sources[0], Path(tmp))
        self.assertIn("exited with 1", result["ptx_error"])
        self.assertEqual(result["sass"], "sass text")
        self.assertIsNone(result["score"])

    def test_profile_replay_selects_the_requested_architecture(self) -> None:
        worker = self.script["compile_pair"].remote
        with self.assertRaises(ValueError):
            self.script["main"](gpu="B200")
        worker.assert_not_called()
        worker.side_effect = RuntimeError("offline")
        for gpu, architecture in (("H100", "sm_90"), ("B200", "sm_100")):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.script["main"](profile_controls=True, gpu=gpu)
            worker.assert_called_with(True, architecture)

    def test_compile_failures_are_saved_before_error(self) -> None:
        attempts = []
        with patch("shutil.which", return_value=None):
            for source in self.sources:
                with tempfile.TemporaryDirectory() as tmp:
                    attempts.append(self.script["inspect_kernel"](source, Path(tmp)))
        report = {"version": 1, "attempts": attempts, **self.script["compare"](attempts)}
        self.script["compile_pair"].remote.return_value = report
        with (contextlib.redirect_stdout(io.StringIO()), patch.object(Path, "mkdir"),
              patch.object(Path, "write_text") as write, self.assertRaises(RuntimeError)):
            self.script["main"]()
        saved = json.loads(write.call_args.args[0])
        self.assertFalse(saved["complete"])
        self.assertEqual([a["status"] for a in saved["attempts"]], ["compile_error"] * 2)
