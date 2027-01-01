"""Validate timing data emitted by the fixed RMSNorm CUDA event harness."""

import json
import math
from statistics import median

from kevolve.models import JsonValue


DEFAULT_SHAPE = (1024, 4096)
RMSNORM_SHAPES = (DEFAULT_SHAPE, (2048, 2048), (1024, 4095))


def _validate_shape(shape: tuple[int, int]) -> None:
    if shape not in RMSNORM_SHAPES or any(type(n) is not int for n in shape):
        raise ValueError("unsupported RMSNorm benchmark shape")


def benchmark_flag(shape: tuple[int, int]) -> str:
    _validate_shape(shape)
    if shape == DEFAULT_SHAPE:
        return "--benchmark"
    return f"--benchmark-{shape[0]}x{shape[1]}"


def parse_rmsnorm_timing(
    stdout: str, architecture: str, shape: tuple[int, int] = DEFAULT_SHAPE,
) -> dict[str, JsonValue]:
    _validate_shape(shape)
    lines = stdout.splitlines()
    if len(lines) != 3 or lines[0] != "RMSNorm verified" or not lines[1].strip():
        raise ValueError("missing RMSNorm verification or device identity")
    data = json.loads(lines[2])
    expected = {
        "rows": shape[0], "width": shape[1], "launches_per_sample": 10,
        "architecture": architecture,
    }
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected workload, device architecture or timing protocol")
    count, duration = data.get("warmups"), data.get("warmup_ms")
    if (type(count) is not int or not 0 < count <= 100000 or count % 10
            or type(duration) not in (float, int) or not math.isfinite(duration)
            or duration < 500):
        raise ValueError("incomplete CUDA event warm-up")
    for key in ("driver_api", "cuda_headers"):
        if type(data.get(key)) is not int or data[key] <= 0:
            raise ValueError(f"missing CUDA version for {key}")
    samples = data.get("samples_ms")
    if not isinstance(samples, list) or len(samples) != 11 or not all(
        type(v) in (int, float) and math.isfinite(v) and v > 0 for v in samples
    ):
        raise ValueError("expected eleven positive, finite CUDA event samples")
    return {
        **expected, "gpu": lines[1], "driver_api": data["driver_api"],
        "warmups": count, "warmup_ms": duration,
        "cuda_headers": data["cuda_headers"], "samples_ms": samples,
        "min_ms": min(samples), "median_ms": median(samples), "max_ms": max(samples),
    }
