"""Profile trusted RMSNorm implementations separately from their event timings."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from kevolve.environment import file_digests, run_probe
from kevolve.models import Candidate
from kevolve.profiling import METRICS, SHAPE, WIDE_CONTROLS, controls, counters, launches, summarize
from kevolve.ptxas import parse_resource_usage
from rmsnorm_library import capture, check, prepare, time_graph


ROOT = Path("/work")


def activity(operation: Callable[[], torch.Tensor], expected: torch.Tensor, tmp: Path) -> dict:
    """Trace one warm call without graph capture to identify individual launches."""
    try:
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            output = operation()
            torch.cuda.synchronize()
        path = tmp / "activity.json"
        trace.export_chrome_trace(str(path))
        events = launches(json.loads(path.read_text()))
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        return {"status": "unavailable", "error": str(error)}
    check(output, expected)
    return {"status": "collected" if events else "unavailable", "kernels": events}


def inductor_sources(cache: Path) -> dict[str, list[str]]:
    """Record compiler evidence only for wrappers containing the target shape."""
    records = {}
    for path in cache.rglob("*.py"):
        body = path.read_text()
        if "(1024, 4096)" in body:
            records[path.name] = [
                line.strip()[:500] for line in body.splitlines() if any(
                    part in line for part in ("tl.", "BLOCK", "triton_", "extern_kernels.")
                )
            ][:100]
    return records


def collect_ncu(tmp: Path, arch: str, names: list[str]) -> dict:
    # Only the marked calls in the subprocess are profiled. Preserve failures
    # such as driver counter permissions, without changing device settings.
    path = tmp / "ncu.csv"
    command = [
        "ncu", "--profile-from-start", "off", "--clock-control", "none",
        "--cache-control", "none", "--metrics", ",".join(METRICS),
        "--page", "raw", "--csv", "--print-units", "base", "--log-file", str(path),
        sys.executable, __file__, arch,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120,
                                env={**os.environ, "PYTHONPATH": "/work/src"})
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"status": "unavailable", "error": str(exc)}
    raw = path.read_text() if path.exists() else ""
    return {**counters(raw, result.returncode, names), "stderr": result.stderr[-2500:],
            "stdout": result.stdout[-1000:]}


def counter_target(arch: str) -> None:
    report = {"architecture": arch, "builds": {}, "verified": []}
    stream = torch.cuda.Stream()
    with tempfile.TemporaryDirectory() as folder, torch.no_grad(), torch.cuda.stream(stream):
        cases = prepare(report, ROOT, Path(folder), stream, controls(ROOT), wide_controls=WIDE_CONTROLS)
        shape, operations, expected = next(cases)
        if tuple(shape) != SHAPE:
            raise ValueError("unexpected workload")
        operations.pop("eager")
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            outputs = [operation() for operation in operations.values()]
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        for output in outputs:
            check(output, expected)


def run(report: dict, tmp: Path) -> None:
    code = controls(ROOT)
    report.update(
        shape=list(SHAPE), threads={k: 512 if k in WIDE_CONTROLS else 256 for k in code},
        builds={}, verified=[], repeats=[], activity={},
        sources={k: Candidate.from_source(v).to_dict() for k, v in code.items()},
        fixtures=file_digests({"reference": ROOT / "src/kevolve/harness/rmsnorm.hpp",
                               "exporter": ROOT / "rmsnorm_fixtures.cpp"}),
        profiler=run_probe(["ncu", "--version"]),
    )
    stream = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        cases = prepare(report, ROOT, tmp, stream, code, wide_controls=WIDE_CONTROLS)
        for shape, operations, expected in cases:
            if tuple(shape) != SHAPE:
                continue
            operations.pop("eager")
            names = report["order"] = list(operations)
            report["stage"] = "capture"
            graphs = {k: capture(op, stream, expected) for k, op in operations.items()}
            for i in range(6):
                measurements = {}
                report["repeats"].append(measurements)
                for name in (names if i % 2 == 0 else reversed(names)):
                    report["stage"] = f"repeat {i} {name}"
                    measurements[name] = time_graph(*graphs[name], expected)
            report["stage"] = "activity"
            for name, operation in operations.items():
                report["activity"][name] = activity(operation, expected, tmp)
            report["inductor"] = inductor_sources(Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]))
            graphs.clear()

    for build in report["builds"].values():
        build["resources"] = parse_resource_usage(build["log"])
    report["timings"] = summarize(report["repeats"], report["order"])
    print("Verified unprofiled timings", report["timings"], flush=True)
    report["stage"] = "counters"
    report["ncu"] = collect_ncu(tmp, report["architecture"], report["order"])
    report.update(stage="done", complete=True)


if __name__ == "__main__":
    counter_target(sys.argv[1])
