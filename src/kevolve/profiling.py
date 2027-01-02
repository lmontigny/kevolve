"""Fixed controls and evidence checks for the RMSNorm profiling experiment."""

import csv
from io import StringIO
import math
from pathlib import Path
from statistics import median

from kevolve.baselines import sources
from kevolve.transfer import BLOCK_ID, VECTOR_ID


SHAPE = (1024, 4096)
WIDE_CONTROLS = ("block512", "restrict512")
METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum",
    "smsp__inst_executed.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
)


def controls(root: Path) -> dict[str, str]:
    """Cross width specialization with non-aliasing on the reviewed block source."""
    templates = sources(root)
    block = templates[BLOCK_ID]
    # The inlined helper preserves the dynamic path for every other width.
    signature = 'extern "C" __global__ void rmsnorm_candidate('
    specialized = block.replace(signature, "__device__ __forceinline__ void normalize_row(")
    specialized += """
extern "C" __global__ void rmsnorm_candidate(
    const float* input, const float* weight, float* output,
    int rows, int width, float epsilon) {
  if (width == 4096)
    normalize_row(input, weight, output, rows, 4096, epsilon);
  else
    normalize_row(input, weight, output, rows, width, epsilon);
}
"""

    def restrict(code: str) -> str:
        # The fixed loader allocates three disjoint buffers.
        return code.replace("float* ", "float* __restrict__ ")

    wide = block.replace("constexpr int kWarps = 8;", "constexpr int kWarps = 16;")
    return {
        "block": block,
        "restrict": restrict(block),
        "block512": wide,
        "restrict512": restrict(wide),
        "fixed": specialized,
        "fixed_restrict": restrict(specialized),
        "vector_down": templates[VECTOR_ID],
        "vector_xor": templates["4734ae53d8d8266a"],
        "vector_full": templates["7477d4d2cb50afb6"],
    }


def launches(trace: dict) -> list[dict]:
    """Keep actual CUDA activity metadata, without treating profiler durations as timings."""
    keys = ("grid", "block", "registers per thread", "shared memory",
            "est. achieved occupancy %")
    return [
        {"name": event["name"], **{k: event["args"][k] for k in keys if k in event["args"]}}
        for event in trace["traceEvents"] if event.get("cat") == "kernel"
    ]


def counters(raw: str, returncode: int, names: list[str]) -> dict:
    """Fail closed on unavailable counters, failed profiler runs and missing values."""
    result = {"status": "unavailable", "returncode": returncode, "raw": raw}
    if returncode or "==ERROR==" in raw:
        return result
    lines = raw.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID",')), None)
    if start is None:
        return result
    rows = []
    for row in csv.DictReader(StringIO("\n".join(lines[start:]))):
        if not (row.get("ID") or "").isdigit():
            continue
        try:
            values = {name: float(row[name].replace(",", "")) for name in METRICS}
        except (KeyError, AttributeError, ValueError):
            return result
        if not all(math.isfinite(value) and value >= 0 for value in values.values()):
            return result
        kernel = row.get("Kernel Name")
        if not kernel or len(rows) >= len(names) or int(row["ID"]) != len(rows):
            return result
        rows.append({"control": names[len(rows)], "kernel": kernel, "metrics": values})
    if rows and len(rows) == len(names):
        result.update(status="collected", rows=rows)
    return result


def summarize(repeats: list[dict], names: list[str]) -> dict[str, dict]:
    """Require six complete alternating passes before summarizing unprofiled events."""
    if not names or len(repeats) != 6:
        raise ValueError("incomplete timing passes")
    for i, run in enumerate(repeats):
        if list(run) != (names if i % 2 == 0 else names[::-1]):
            raise ValueError("missing or out-of-order measurement")
        for record in run.values():
            samples = record["samples_ms"]
            if (len(samples) != 11 or not all(math.isfinite(x) and x > 0 for x in samples)
                    or not math.isfinite(record["warmup_ms"]) or record["warmup_ms"] < 500
                    or median(samples) != record["median_ms"]):
                raise ValueError("invalid event timing")
    summary = {}
    for name in names:
        times = [run[name]["median_ms"] for run in repeats]
        summary[name] = {"median_ms": median(times), "min_ms": min(times), "max_ms": max(times)}
    return summary
