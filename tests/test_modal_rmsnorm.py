"""Exercise the optional Modal entry point without an SDK, network or GPU."""

from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch


class ModalTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        modal = Mock()
        modal.is_local.return_value = False
        app = modal.App.return_value
        app.local_entrypoint.return_value = lambda fn: fn
        self.worker = app.function.return_value.return_value
        script = Path(__file__).resolve().parents[1] / "scripts" / "modal_rmsnorm.py"
        with patch.dict(sys.modules, {"modal": modal}):
            self.runner = runpy.run_path(str(script))

    def test_native_architecture_and_exact_request(self) -> None:
        for gpu, name, cap, target, request in (
            ("T4", "Tesla T4", "7.5", "sm_75", "T4"),
            ("H100", "NVIDIA H100 80GB HBM3", "9.0", "sm_90", "H100!"),
            ("B200", "NVIDIA B200", "10.0", "sm_100", "B200"),
        ):
            with self.subTest(gpu=gpu):
                info = f"{name}, {cap}, driver, memory"
                self.assertEqual(self.runner["architecture"](gpu, info), target)
                self.worker.with_options.return_value.remote.side_effect = RuntimeError("offline")
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    self.runner["main"](gpu=gpu.lower(), iterations=3)
                self.worker.with_options.assert_called_with(gpu=request)
                self.worker.with_options.return_value.remote.assert_called_with(gpu, 3, 0, False)

    def test_rejects_mismatches_before_benchmarking(self) -> None:
        for info in (
            "NVIDIA H200, 9.0, driver, memory",
            "NVIDIA H100, 8.9, driver, memory",
            "NVIDIA H100, 9.0, driver, memory\nNVIDIA H100, 9.0, driver, memory",
            "",
        ):
            with self.subTest(info=info), self.assertRaises(RuntimeError):
                self.runner["architecture"]("H100", info)

    def test_invalid_requests_never_launch_a_worker(self) -> None:
        for options in ({"gpu": "H100:8"}, {"gpu": "B200+"}, {"iterations": 33}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.runner["main"](**options)
        self.worker.with_options.assert_not_called()
