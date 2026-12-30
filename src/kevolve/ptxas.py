"""Parse ptxas resource usage reported by `nvcc --resource-usage`.

The format differs between CUDA releases: barriers appear from CUDA 12.8,
cumulative stack size from 12.4 and compile time from 12.8. Values that a
release does not report are kept as None (unknown) rather than zero. Shared
memory is the exception: every release omits the `smem` field when a kernel
uses none, so its absence on a parsed usage line means zero.
"""

from __future__ import annotations

import re

from kevolve.models import JsonValue


PARSER_VERSION = 1

_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_PROPERTIES = re.compile(r"Function properties for (\S+)")
_FRAME = re.compile(
    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
)
_USED = re.compile(r"ptxas info\s*: Used (\d+) registers?(.*)")
_FIELDS = {
    "barriers": re.compile(r"used (\d+) barriers?"),
    "shared_bytes": re.compile(r"(\d+) bytes smem"),
    "cumulative_stack_bytes": re.compile(r"(\d+) bytes cumulative stack size"),
}
_COMPILE_TIME = re.compile(r"Compile time = ([0-9.]+) ms")


def _empty(architecture: str) -> dict[str, JsonValue]:
    return {
        "architecture": architecture,
        "registers": None,
        "shared_bytes": None,
        "stack_frame_bytes": None,
        "cumulative_stack_bytes": None,
        "spill_store_bytes": None,
        "spill_load_bytes": None,
        "barriers": None,
    }


def parse_resource_usage(output: str) -> dict[str, JsonValue]:
    """Return per-kernel resources and compiler warnings from ptxas output."""
    kernels: dict[str, dict[str, JsonValue]] = {}
    current: dict[str, JsonValue] | None = None
    warnings: list[JsonValue] = []
    compile_ms: JsonValue = None
    for line in output.splitlines():
        if line.startswith("ptxas warning"):
            warnings.append(line.split(":", 1)[-1].strip())
            continue
        if match := _ENTRY.search(line):
            current = kernels.setdefault(match.group(1), _empty(match.group(2)))
        elif match := _PROPERTIES.search(line):
            current = kernels.setdefault(match.group(1), _empty("unknown"))
        elif current is not None and (match := _FRAME.search(line)):
            frame, stores, loads = (int(value) for value in match.groups())
            current["stack_frame_bytes"] = frame
            current["spill_store_bytes"] = stores
            current["spill_load_bytes"] = loads
        elif current is not None and (match := _USED.search(line)):
            current["registers"] = int(match.group(1))
            rest = match.group(2)
            current["shared_bytes"] = 0
            for key, pattern in _FIELDS.items():
                if field := pattern.search(rest):
                    current[key] = int(field.group(1))
        elif match := _COMPILE_TIME.search(line):
            compile_ms = float(match.group(1))
    return {
        "parser_version": PARSER_VERSION,
        "status": "parsed" if kernels else "not_reported",
        "kernels": dict(kernels),
        "warnings": warnings,
        "compile_ms": compile_ms,
    }


def summarize(resources: JsonValue, kernel: str) -> str | None:
    """A compact line for model prompts. Unknown values are shown as '?'."""
    if not isinstance(resources, dict):
        return None
    kernels = resources.get("kernels")
    if not isinstance(kernels, dict) or not isinstance(kernels.get(kernel), dict):
        return None
    usage = kernels[kernel]

    def value(key: str, unit: str = "") -> str:
        item = usage.get(key)
        return "?" if item is None else f"{item}{unit}"

    return (
        f"registers={value('registers')} smem={value('shared_bytes', 'B')} "
        f"stack={value('stack_frame_bytes', 'B')} "
        f"spill_stores={value('spill_store_bytes', 'B')} "
        f"spill_loads={value('spill_load_bytes', 'B')} barriers={value('barriers')}"
    )
