"""Profile the fixed 1024 x 4096 comparison on one exact H100 or B200."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import uuid

import modal

from scripts.modal_baselines import dependencies, runtime, with_library
from scripts.modal_rmsnorm import TARGETS, gpu_environment


app = modal.App("kevolve-profile")
image = with_library(runtime.run_commands(
    "command -v ncu || (apt-get update && DEBIAN_FRONTEND=noninteractive "
    "apt-get install -y --no-install-recommends cuda-nsight-compute-12-8)",
    "ncu --version",
))
if modal.is_local():
    image = image.add_local_file(Path(__file__).with_name("rmsnorm_profile.py"),
                                 remote_path="/work/rmsnorm_profile.py")


@app.function(image=image, timeout=120, retries=0)
def preflight() -> dict:
    return {"packages": dependencies(),
            "ncu": subprocess.check_output(["ncu", "--version"], text=True).strip()}


@app.function(image=image, gpu=TARGETS["B200"][0], cpu=4, memory=16384,
              block_network=True, restrict_modal_access=True, single_use_containers=True,
              max_containers=1, timeout=360, retries=0)
def experiment(gpu: str) -> dict:
    sys.path[:0] = ["/work/src", "/work"]
    report = gpu_environment(gpu)
    report.update(study="rmsnorm_profile", complete=False, stage="dependencies")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(tmp / "inductor")
        try:
            report["packages"] = dependencies()
            from kevolve.environment import run_probe
            from rmsnorm_profile import run

            probe = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit",
                     "--format=csv"]
            report["before"] = run_probe(probe)
            run(report, tmp)
            report["after"] = run_probe(probe)
        except Exception:
            report.update(complete=False, error=traceback.format_exc()[-4000:])
    return report


@app.local_entrypoint()
def main(prepare_only: bool = False, gpu: str = "B200", resume: str = "") -> None:
    gpu = gpu.upper()
    if gpu not in ("H100", "B200"):
        raise ValueError("gpu must be H100 or B200")
    if prepare_only and resume:
        raise ValueError("choose either preflight or resume")
    if prepare_only:
        print(preflight.remote())
        return
    if resume:
        call = modal.FunctionCall.from_id(resume)
    else:
        call = experiment.with_options(gpu=TARGETS[gpu][0]).spawn(gpu)
    print(f"Retrieve this run with --resume {call.object_id}", flush=True)
    report = call.get()
    if report.get("study") != "rmsnorm_profile":
        raise ValueError("not a profiling report")
    report["function_call"] = call.object_id
    path = Path(".kevolve/modal") / f"profile-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    if not report["complete"]:
        raise RuntimeError(f"Incomplete at {report['stage']}. Inspect {path}")
    print(report["gpu"], "Nsight counters", report["ncu"]["status"])
    for name, measurement in report["timings"].items():
        print(name, f"{measurement['median_ms'] * 1000:.3f} us",
              "activity", report["activity"][name]["status"])
