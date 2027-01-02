"""Opt-in library and tuning comparisons on one exact GPU per invocation."""

import json
from pathlib import Path
import sys
import traceback
import uuid

import modal

from scripts.modal_rmsnorm import IMAGE, TARGETS, gpu_environment, with_sources


app = modal.App("kevolve-baselines")
runtime = (
    modal.Image.from_registry(IMAGE, add_python="3.12")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("cupy-cuda12x==13.6.0", "kernel-tuner==1.6.1", "numpy==2.2.6")
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "1", "OMP_NUM_THREADS": "1"})
)


def with_library(image: modal.Image) -> modal.Image:
    image = with_sources(image)
    if modal.is_local():
        for name in ("rmsnorm_library.py", "rmsnorm_fixtures.cpp"):
            image = image.add_local_file(Path(__file__).with_name(name), remote_path="/work/" + name)
    return image


image = with_library(runtime)


def dependencies() -> dict:
    from importlib.metadata import version

    import cupy
    from kernel_tuner.searchspace import Searchspace
    import torch

    space = Searchspace({"config": list(range(32))}, [], 1024)
    if space.size != 32 or torch.version.cuda != "12.8":
        raise RuntimeError("unexpected tuning space or PyTorch CUDA build")
    return {"torch": str(torch.__version__), "cupy": cupy.__version__,
            "kernel_tuner": version("kernel-tuner"), "numpy": version("numpy")}


@app.function(image=image, timeout=120, retries=0)
def preflight() -> dict:
    sys.path.insert(0, "/work/src")
    from kevolve.baselines import proposal_sets, sources
    packages = dependencies()
    proposal_sets(list(sources(Path("/work")))[1:], {})
    return packages


@app.function(image=image, gpu=TARGETS["H100"][0], cpu=4, memory=16384,
              block_network=True, restrict_modal_access=True, single_use_containers=True,
              max_containers=1, timeout=600, retries=0)
def experiment(gpu: str, historical: dict) -> dict:
    sys.path[:0] = ["/work/src", "/work"]
    report = gpu_environment(gpu)
    report.update(study="rmsnorm_graph", complete=False, stage="dependencies")
    try:
        report["packages"] = dependencies()
        from kevolve.environment import run_probe
        from rmsnorm_library import run

        probe = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit",
                 "--format=csv"]
        report["before"] = run_probe(probe)
        run(report, historical)
        report["after"] = run_probe(probe)
    except Exception:
        report.update(complete=False, error=traceback.format_exc()[-4000:])
    return report


@app.local_entrypoint()
def main(prepare_only: bool = False, gpu: str = "H100", comparison: str = "",
         resume: str = "") -> None:
    gpu = gpu.upper()
    if gpu not in ("H100", "B200"):
        raise ValueError("gpu must be H100 or B200")
    if prepare_only and (resume or comparison):
        raise ValueError("preflight takes no report")
    if prepare_only:
        print(preflight.remote())
        return
    if resume:
        call = modal.FunctionCall.from_id(resume)
    else:
        historical = {}
        if comparison:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            from kevolve.baselines import historical_choices, sources

            historical = historical_choices(json.loads(Path(comparison).read_text()), gpu)
            eligible = set(list(sources(Path(__file__).resolve().parents[1]))[1:])
            if any(not set(batch) <= eligible for trials in historical.values() for batch in trials):
                raise ValueError("unrecognized historical proposal")
        call = experiment.with_options(gpu=TARGETS[gpu][0]).spawn(gpu, historical)
    print(f"Retrieve this run with --resume {call.object_id}", flush=True)
    report = call.get()
    if report.get("study") != "rmsnorm_graph":
        raise ValueError("not a library baseline report")
    report["function_call"] = call.object_id
    path = Path(".kevolve/modal") / f"baselines-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    if not report["complete"]:
        raise RuntimeError(f"Incomplete at {report['stage']}. Inspect {path}")
    for case in report["cases"]:
        print(case["summary"])
