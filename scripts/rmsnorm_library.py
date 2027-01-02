"""Trusted GPU worker for the matched CUDA graph comparison. Modal dependencies only."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
import tempfile

import cupy as cp
import numpy as np
import torch

from kevolve.baselines import proposal_sets, select, sources, summarize
from kevolve.benchmark import RMSNORM_SHAPES
from kevolve.environment import file_digests
from kevolve.transfer import BLOCK_ID, VECTOR_ID


def fixtures(
    root: Path, tmp: Path,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]]:
    executable = tmp / "fixtures"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(root / "src/kevolve/harness"),
                    str(root / "rmsnorm_fixtures.cpp"), "-o", str(executable)], check=True)
    data = subprocess.check_output([str(executable)])
    offset = 0

    def tensor(count, dtype):
        nonlocal offset
        array = np.frombuffer(data, dtype, count, offset)
        offset += array.nbytes
        return torch.from_numpy(array.copy()).cuda()

    for index in range(9 + len(RMSNORM_SHAPES)):
        rows, width, eps = struct.unpack_from("=iif", data, offset)
        offset += 12
        if index >= 9 and (rows, width) != RMSNORM_SHAPES[index - 9]:
            raise ValueError("unexpected timed shape")
        yield (tensor(rows * width, np.float32).view(rows, width),
               tensor(width, np.float32), eps,
               tensor(rows * width, np.float64).view(rows, width))
    if offset != len(data):
        raise ValueError("unexpected trailing fixture data")


def check(output: torch.Tensor, expected: torch.Tensor) -> None:
    if output.shape != expected.shape or output.dtype != torch.float32:
        raise ValueError("incorrect shape or precision")
    torch.testing.assert_close(output.double(), expected, rtol=1e-4, atol=1e-5)


def bind(
    kernel: cp.RawKernel, x: torch.Tensor, weight: torch.Tensor, eps: float,
    stream: torch.cuda.Stream, *, threads: int = 256,
) -> Callable[[], torch.Tensor]:
    output = torch.full_like(x, float("nan"))
    rows, width = x.shape
    external = cp.cuda.ExternalStream(stream.cuda_stream)
    with external:
        args = (cp.from_dlpack(x), cp.from_dlpack(weight), cp.from_dlpack(output),
                np.int32(rows), np.int32(width), np.float32(eps))

    def launch():
        kernel((rows,), (threads,), args, stream=external)
        return output

    return launch


def capture(
    operation: Callable[[], torch.Tensor], stream: torch.cuda.Stream, expected: torch.Tensor,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
    # All lazy initialization and torch.compile work finishes before capture.
    for _ in range(3):
        output = operation()
    check(output, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(10):
            output = operation()
    output.fill_(float("nan"))
    graph.replay()
    check(output, expected)
    return graph, output


def time_graph(
    graph: torch.cuda.CUDAGraph, output: torch.Tensor, expected: torch.Tensor,
) -> dict:
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for batches in range(1, 100001):
        graph.replay()
        stop.record()
        stop.synchronize()
        warmup = start.elapsed_time(stop)
        if warmup >= 500:
            break
    else:
        raise RuntimeError("incomplete warm-up")
    samples = []
    for _ in range(11):
        output.fill_(float("nan"))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 10)
    check(output, expected)
    if not all(np.isfinite(v) and v > 0 for v in samples):
        raise ValueError("invalid CUDA event samples")
    return {"warmups": batches * 10, "warmup_ms": warmup, "samples_ms": samples,
            "median_ms": median(samples)}


def prepare(
    report: dict, root: Path, tmp: Path, stream: torch.cuda.Stream, sources_by_id: dict[str, str],
    *, wide_controls: tuple[str, ...] = (),
) -> Iterator[tuple[list[int], dict[str, Callable], torch.Tensor]]:
    """Build reviewed sources and verify all operations before yielding timed inputs."""
    kernels = {}
    for key, source in sources_by_id.items():
        report["stage"] = f"compile {key}"
        path = tmp / f"{key}.cu"
        path.write_text(source)
        cubin = path.with_suffix(".cubin")
        build = subprocess.run(
            ["nvcc", "--std=c++17", "-arch=" + report["architecture"], "--cubin",
             "--resource-usage", str(path), "-o", str(cubin)], capture_output=True, text=True,
        )
        report["builds"][key] = {"returncode": build.returncode, "log": build.stderr}
        build.check_returncode()
        kernels[key] = cp.RawModule(path=str(cubin)).get_function("rmsnorm_candidate")

    def rmsnorm(x, weight, eps):
        return torch.nn.functional.rms_norm(x, (x.shape[1],), weight, eps)

    for index, (x, weight, eps, expected) in enumerate(fixtures(root, tmp)):
        shape = list(x.shape)
        report["stage"] = f"verify {shape}"
        if index == 0:
            try:
                check(torch.full_like(x, float("nan")), expected)
            except AssertionError:
                report["nan_control_rejected"] = True
            else:
                raise RuntimeError("unwritten output passed")
        torch.compiler.reset()
        compiled = torch.compile(rmsnorm, fullgraph=True, dynamic=False)
        # Only the trusted profiling study requests the explicit 512-thread controls.
        operations = {
            key: bind(kernel, x, weight, eps, stream, threads=512 if key in wide_controls else 256)
            for key, kernel in kernels.items()
        }
        operations["eager"] = lambda: rmsnorm(x, weight, eps)
        operations["compiled"] = lambda: compiled(x, weight, eps)
        for key, operation in operations.items():
            report["stage"] = f"verify {shape} {key}"
            check(operation(), expected)
        report["verified"].append(shape)
        if index >= 9:
            yield shape, operations, expected


def run(report: dict, historical: dict) -> None:
    root = Path("/work")
    sources_by_id = sources(root)
    policies = proposal_sets(list(sources_by_id)[1:], historical)
    report.update(
        complete=False, policies=policies, cases=[], builds={}, verified=[],
        fixtures=file_digests({"reference": root / "src/kevolve/harness/rmsnorm.hpp",
                               "exporter": root / "rmsnorm_fixtures.cpp"}),
    )
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as folder, torch.no_grad(), torch.cuda.stream(stream):
        tmp = Path(folder)
        cases = prepare(report, root, tmp, stream, sources_by_id)
        for index, (shape, operations, expected) in enumerate(cases, start=9):
            case = {"shape": shape, "screen": {}, "repeats": [], "complete": False}
            report["cases"].append(case)
            order = list(sources_by_id)
            random.Random(index).shuffle(order)
            graphs = {}
            for key in order:
                report["stage"] = f"screen {shape} {key}"
                graphs[key] = capture(operations[key], stream, expected)
                case["screen"][key] = time_graph(*graphs[key], expected)
            eligible = policies if index == 9 else {
                p: policies[p] for p in ("seeded", "kernel_tuner")
            }
            scores = {key: case["screen"][key]["median_ms"] for key in sources_by_id}
            winners = case["winners"] = select(scores, eligible)
            finalists = sorted({BLOCK_ID, VECTOR_ID, "eager", "compiled"}.union(*winners.values()))
            for key in ("eager", "compiled"):
                report["stage"] = f"capture {shape} {key}"
                graphs[key] = capture(operations[key], stream, expected)
            for repeat in range(4):
                measurements = {}
                case["repeats"].append(measurements)
                for key in (finalists if repeat % 2 == 0 else reversed(finalists)):
                    report["stage"] = f"repeat {shape} {repeat} {key}"
                    measurements[key] = time_graph(*graphs[key], expected)
            case["complete"] = True
            case["summary"] = summarize(case)
            print(case["summary"], flush=True)
            graphs.clear()
    report.update(stage="done", complete=True)
