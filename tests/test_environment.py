import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
import tempfile
import unittest

from kevolve.environment import file_digests, host_environment, run_probe
from kevolve.evaluator import CudaEvaluator, MockEvaluator


NVCC_VERSION = """nvcc: NVIDIA (R) Cuda compiler driver
Cuda compilation tools, release 13.4, V13.4.92
Build cuda_13.4.r13.4/compiler.38855100_0
"""


class HostEnvironmentTests(unittest.TestCase):
    def test_is_json_and_omits_identifying_data(self) -> None:
        environment = host_environment()
        text = json.dumps(environment)
        self.assertEqual(environment["python_version"], platform.python_version())
        self.assertNotIn(socket.gethostname(), text)
        self.assertNotIn(str(Path.home()), text)

    def test_file_digests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixed = Path(directory) / "fixed.cu"
            fixed.write_bytes(b"fixed")
            digests = file_digests({"fixed": fixed, "missing": fixed.with_name("x")})
        self.assertEqual(digests["fixed"], hashlib.sha256(b"fixed").hexdigest())
        self.assertEqual(digests["missing"], "unreadable: FileNotFoundError")

    def test_probe_records_missing_tool_and_output_without_path(self) -> None:
        missing = run_probe(["/nonexistent/kevolve-tool", "--version"])
        self.assertEqual(missing, {"tool": "kevolve-tool", "available": False})
        found = run_probe([sys.executable, "-c", "print('ok')"])
        self.assertEqual((found["returncode"], found["stdout"]), (0, "ok\n"))
        self.assertNotIn("/", found["tool"])


class EvaluatorEnvironmentTests(unittest.TestCase):
    def test_mock_environment_is_labelled_synthetic(self) -> None:
        environment = MockEvaluator(seed=3).environment()
        self.assertEqual(environment["backend"], "mock")
        self.assertIn("synthetic", environment["note"])

    def test_cuda_environment_parses_compiler_and_gpus(self) -> None:
        commands = []

        def probe(command):
            commands.append(command)
            if command[0] == "nvidia-smi":
                return {
                    "tool": "nvidia-smi",
                    "available": True,
                    "returncode": 0,
                    "stdout": "NVIDIA GeForce RTX 4070 SUPER, 580.95, 8.9, 12282 MiB\n",
                }
            return {"tool": "nvcc", "available": True, "returncode": 0,
                    "stdout": NVCC_VERSION}

        environment = CudaEvaluator(
            nvcc="/opt/cuda/bin/nvcc", verify_rmsnorm=True, probe=probe
        ).environment()
        json.dumps(environment, allow_nan=False)
        self.assertEqual(commands[0], ["/opt/cuda/bin/nvcc", "--version"])
        self.assertEqual(environment["nvcc_release"], "13.4, V13.4.92")
        self.assertEqual(environment["gpu_list"], [{
            "name": "NVIDIA GeForce RTX 4070 SUPER",
            "driver_version": "580.95",
            "compute_cap": "8.9",
            "memory.total": "12282 MiB",
        }])
        self.assertEqual(environment["architecture"], "sm_89")
        harness = Path(__file__).resolve().parents[1] / "src" / "kevolve" / "harness"
        self.assertEqual(
            environment["harness_sha256"]["verify.cu"],
            hashlib.sha256((harness / "verify.cu").read_bytes()).hexdigest(),
        )

    def test_cuda_environment_without_tools(self) -> None:
        environment = CudaEvaluator(
            nvcc="nvcc", probe=lambda command: {"tool": command[0], "available": False}
        ).environment()
        self.assertIsNone(environment["nvcc_release"])
        self.assertEqual(environment["gpu_list"], [])
        self.assertNotIn("harness_sha256", environment)


if __name__ == "__main__":
    unittest.main()
