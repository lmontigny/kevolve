"""Recompile measured RMSNorm pairs on a CPU-only Modal worker."""

import difflib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

import modal

from scripts.modal_rmsnorm import IMAGE, image


app = modal.App("kevolve-compiler")
ARCH = "sm_90"
IDS = ("fd97b2cba14c4197", "66fa4af6a74bc562")
EDIT = "float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);"


def sources(template: str) -> tuple[str, str]:
    """Replay the accepted edit through the trusted generator, without a model."""
    from kevolve.models import Candidate
    from kevolve.rmsnorm_edit import RmsnormEditGenerator

    generator = RmsnormEditGenerator(template, lambda _: EDIT)
    parent = Candidate.from_source(generator.baseline)
    edited = generator.generate(parent, iteration=1, feedback={})
    if (parent.candidate_id, Candidate.from_source(edited).candidate_id) != IDS:
        raise ValueError("RMSNorm source IDs differ from the H100 experiment")
    return parent.source, edited


def inspect_kernel(source: str, directory: Path, architecture: str = ARCH) -> dict:
    from kevolve.evaluator import CudaEvaluator
    from kevolve.models import Candidate

    cubin = directory / "candidate.cubin"

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
        # Keep the exact cubin before the compile-only evaluator removes its workspace.
        result = subprocess.run(command, **kwargs)
        if "--cubin" in command and result.returncode == 0:
            shutil.copyfile(Path(kwargs["cwd"]) / cubin.name, cubin)
        return result

    evaluator = CudaEvaluator(architecture=architecture, artifact_dir=directory, runner=run)
    result = evaluator.evaluate(Candidate.from_source(source))
    record = result.to_dict()
    record["source"] = source
    # The worker is ephemeral. Embed the text alongside stdout and stderr.
    artifacts = record["feedback"].pop("artifacts", {})
    if "ptx_error" in artifacts:
        record["ptx_error"] = artifacts["ptx_error"]
    try:
        if "ptx" in artifacts:
            record["ptx"] = (directory / artifacts["ptx"]).read_text()
            record["ptx_sha256"] = artifacts["ptx_sha256"]
        if result.status.value == "compiled" and cubin.exists():
            dump = subprocess.run(
                ["cuobjdump", "--dump-sass", cubin.name], cwd=directory,
                capture_output=True, text=True, timeout=30, check=False,
            )
            if dump.returncode:
                record["sass_error"] = dump.stderr
            else:
                record["sass"] = dump.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        record["inspection_error"] = str(exc)
    return record


def compare(attempts: list[dict], ids: tuple[str, str] = IDS, architecture: str = ARCH) -> dict:
    """Return raw text diffs only when both artifacts belong to the recorded pair."""
    if tuple(item["candidate_id"] for item in attempts) != ids:
        raise ValueError("unexpected compiler comparison pair")
    for item in attempts:
        kernels = item["feedback"].get("resources", {}).get("kernels", {})
        usage = kernels.get("rmsnorm_candidate", {})
        if (item["status"] != "compiled" or item["score"] is not None
                or ".entry rmsnorm_candidate(" not in item.get("ptx", "")
                or "Function : rmsnorm_candidate" not in item.get("sass", "")
                or usage.get("architecture") != architecture or usage.get("registers") is None):
            return {"complete": False}
    original, edited = attempts
    return {
        "complete": True,
        "diffs": {
            kind: "".join(difflib.unified_diff(
                original[kind].splitlines(keepends=True), edited[kind].splitlines(keepends=True),
                fromfile=f"{ids[0]}.{kind}", tofile=f"{ids[1]}.{kind}",
            ))
            for kind in ("ptx", "sass")
        },
    }


@app.function(image=image, timeout=180, retries=0, max_containers=1,
              block_network=True, restrict_modal_access=True, single_use_containers=True)
def compile_pair(profile_controls: bool = False, architecture: str = ARCH) -> dict:
    sys.path.insert(0, "/work/src")
    if profile_controls:
        from kevolve.profiling import controls

        code = controls(Path("/work"))
        pair = code["block"], code["restrict"]
        ids = ("3579dad74c53b3ed", "c1bdf73ee05c7a5f")
    else:
        pair = sources(Path("/work/kernels/rmsnorm/variants/block.cu").read_text())
        ids = IDS
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    attempts = []
    for source in pair:
        with tempfile.TemporaryDirectory() as tmp:
            attempts.append(inspect_kernel(source, Path(tmp), architecture))
    return {
        "version": 1, "image": IMAGE, "architecture": architecture, "nvcc": nvcc,
        "attempts": attempts, **compare(attempts, ids, architecture),
    }


@app.local_entrypoint()
def main(profile_controls: bool = False, gpu: str = "H100") -> None:
    if gpu not in ("H100", "B200") or (gpu == "B200" and not profile_controls):
        raise ValueError("use H100 or specify --profile-controls for B200")
    report = (compile_pair.remote(True, "sm_100" if gpu == "B200" else "sm_90")
              if profile_controls else compile_pair.remote())
    path = Path(".kevolve/modal") / f"compiler-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    if not report["complete"]:
        raise RuntimeError(f"Incomplete compiler comparison. Inspect {path}")
    print(report["nvcc"])
    for item in report["attempts"]:
        print(item["candidate_id"], item["feedback"]["resources"]["kernels"]["rmsnorm_candidate"])
    for kind, diff in report["diffs"].items():
        print(kind, "different" if diff else "identical")
