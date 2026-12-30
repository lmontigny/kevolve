"""Offline checks for the model-to-device-code boundary."""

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
from kevolve.ollama import OllamaEditor
from kevolve.rmsnorm_edit import FOLD, RmsnormEditGenerator, parse_fold


WORKLOAD = Path(__file__).resolve().parents[1] / "kernels/rmsnorm"
TEMPLATE = (WORKLOAD / "variants/block.cu").read_text()
FIRST = "float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);"
SECOND = "float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);"
THIRD = "float sum = (sums[0] + sums[3]) + (sums[1] + sums[2]);"


class EditTests(unittest.TestCase):
    def test_only_the_designated_region_changes(self):
        model = Mock(side_effect=[FIRST, SECOND])
        gen = RmsnormEditGenerator(TEMPLATE, model)
        parent = Candidate.from_source(gen.baseline)
        self.assertEqual(parent.candidate_id, "fd97b2cba14c4197")
        for i, expression in enumerate((FIRST, SECOND), start=1):
            source = gen.generate(parent, iteration=i, feedback={
                "architecture": "sm_90", "held_out_seed": "hidden",
                "harness_run": {"stderr": "held-out hidden"}, "command": ["hidden"],
                "benchmark": "measured",
                "timing": {"gpu": "synthetic", "rows": 1024, "width": 4096, "median_ms": 1},
            })
            prompt = model.call_args.args[0]
            self.assertNotIn("hidden", prompt)
            data = json.loads(prompt.split("\n", 1)[1])
            self.assertEqual(data["parent"], parent.source)
            self.assertEqual(data["feedback"]["timing"]["median_ms"], 1)
            self.assertEqual(source, gen.baseline.replace(FOLD, parse_fold(expression)[0]))
            parent = Candidate.from_source(source)
        with self.assertRaises(ValueError):
            gen.generate(Candidate.from_source("another kernel"), iteration=3, feedback={})
        for altered in (TEMPLATE.replace(FOLD, ""), TEMPLATE + FOLD):
            with self.assertRaises(ValueError):
                RmsnormEditGenerator(altered, model)

    def test_untrusted_text_never_enters_cuda(self):
        for bad in (
            FIRST + " return;", FIRST + "\n#include <stdio.h>", FIRST + " // comment",
            FIRST + " } __global__ void x() {", FIRST + ' fopen("verify.cu","w");',
            FIRST + " launch<<<1,1>>>();", FIRST + " __syncthreads();",
            FIRST.replace("sums[0]", "input[0]"), FIRST.replace("sums[0]", "sums[1]"),
            FIRST.replace("sums[1]", "sums[4]"), FIRST.replace(" + ", " - "),
            FIRST.replace(" + ", " ++ "), FIRST.replace("sums[3]", "+sums[3]"),
            FIRST.replace("sums[0]", "(sums[0])(sums[0])"),
            "float sum = sums[0];", "float sum = (;", " " * 161 + FIRST, None, {},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_fold(bad)

    def test_baseline_and_commuted_duplicates_are_rejected(self):
        swapped = "float sum = (sums[3]+sums[2])+(sums[0]+sums[1]);"
        linear = "float sum = sums[1]+sums[0]+sums[2]+sums[3];"
        propose = Mock(side_effect=[linear, FIRST, swapped])
        gen = RmsnormEditGenerator(TEMPLATE, propose)
        parent = Candidate.from_source(gen.baseline)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gen.generate(parent, iteration=1, feedback={})
        gen.generate(parent, iteration=2, feedback={})
        self.assertIn("duplicate", propose.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gen.generate(parent, iteration=3, feedback={})

    def test_ollama_rejects_nonstrings_and_extra_fields(self):
        with patch("kevolve.ollama.HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            for reply in ({"statement": FIRST, "harness": "x"}, {"statement": 2}, {}):
                response.read.return_value = json.dumps({"response": json.dumps(reply)})
                with self.assertRaises(ValueError):
                    OllamaEditor("test")("prompt")

    def test_rejections_compile_and_correctness_errors_keep_last_valid_parent(self):
        def process(code=0, stdout="", stderr=""):
            return subprocess.CompletedProcess([], code, stdout, stderr)

        ok = process()
        verified = process(0, "RMSNorm verified\n")
        editor = Mock(side_effect=[FIRST, FIRST, SECOND, THIRD])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kevolve.cli.OllamaEditor", return_value=editor),
            patch("kevolve.evaluator.shutil.which", return_value="nvcc"),
            patch("kevolve.evaluator.run_probe", return_value={}),
            patch("kevolve.evaluator.subprocess.run", side_effect=[
                ok, ok, verified, ok, ok, verified,
                process(1, stderr="compile failed"), ok, ok, process(2, stderr="held-out failure"),
            ]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp) / "history.json"
            code = main(["optimize", str(WORKLOAD), "--generator", "rmsnorm-edit",
                         "--ollama-model", "test", "--iterations", "4", "--backend", "cuda",
                         "--verify-rmsnorm", "--history", str(path)])
            data = json.loads(path.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(data["final_population"], [])
        attempts = data["attempts"]
        self.assertEqual([a["status"] for a in attempts], [
            "verified", "verified", "mutation_error", "compile_error", "incorrect",
        ])
        self.assertIn("duplicate", attempts[2]["error"])
        for attempt in attempts[2:]:
            self.assertEqual(attempt["parent_candidate_id"], attempts[1]["candidate"]["candidate_id"])

    def test_cli_requires_explicit_model_and_fixed_start(self):
        for args in ([], ["--ollama-model", "m", "--variant", "block"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["optimize", str(WORKLOAD), "--generator", "rmsnorm-edit", *args])
