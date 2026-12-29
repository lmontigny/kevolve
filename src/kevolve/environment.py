"""Backend-independent metadata needed to interpret a run later."""

from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import sys

from kevolve import __version__
from kevolve.models import JsonValue


def host_environment() -> dict[str, JsonValue]:
    """Describe the interpreter and operating system, without identifying data.

    The host name, user name and absolute paths are deliberately omitted so
    histories can be shared.
    """
    return {
        "kevolve_version": __version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "byte_order": sys.byteorder,
    }


def file_digests(paths: dict[str, Path]) -> dict[str, JsonValue]:
    """Return SHA-256 digests of fixed files, keyed by a stable label."""
    digests: dict[str, JsonValue] = {}
    for label, path in sorted(paths.items()):
        try:
            digests[label] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            digests[label] = f"unreadable: {type(exc).__name__}"
    return digests


ProbeResult = dict[str, JsonValue]


def run_probe(command: list[str], *, timeout_seconds: float = 10.0) -> ProbeResult:
    """Run a read-only tool query and capture its output or failure.

    The tool name is recorded, but not its absolute path.
    """
    import subprocess

    tool = Path(command[0]).name
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return {"tool": tool, "available": False}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"tool": tool, "available": True, "error": type(exc).__name__}
    return {
        "tool": tool,
        "available": True,
        "returncode": completed.returncode,
        "stdout": completed.stdout[:4000],
        "stderr": completed.stderr[:4000],
    }
