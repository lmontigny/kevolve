"""Opt-in paired comparisons of the original block and vector RMSNorm kernels."""

import json
from pathlib import Path
import sys
import uuid

import modal

from scripts.modal_rmsnorm import TARGETS, gpu_environment, image


app = modal.App("kevolve-transfer")


@app.function(image=image, gpu=TARGETS["H100"][0], timeout=300, retries=0,
              max_containers=1, block_network=True, restrict_modal_access=True,
              single_use_containers=True)
def experiment(gpu: str) -> dict:
    sys.path.insert(0, "/work/src")
    from kevolve.environment import run_probe
    from kevolve.transfer import measure_transfer, summarize_transfer

    report = gpu_environment(gpu)
    probe = ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit",
             "--format=csv"]
    report["before"] = run_probe(probe)
    data = measure_transfer(Path("/work"), report["architecture"])
    report["after"] = run_probe(probe)
    report["transfer"] = data
    if data["complete"]:
        report["summary"] = summarize_transfer(data)
    return report


@app.local_entrypoint()
def main(gpu: str = "H100", resume: str = "") -> None:
    gpu = gpu.upper()
    if gpu not in ("H100", "B200"):
        raise ValueError("gpu must be H100 or B200")
    if resume:
        call = modal.FunctionCall.from_id(resume)
    else:
        call = experiment.with_options(gpu=TARGETS[gpu][0]).spawn(gpu)
    print(f"Retrieve this run with --resume {call.object_id}", flush=True)
    report = call.get()
    report["function_call"] = call.object_id
    path = Path(".kevolve/modal") / f"transfer-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    if not report["transfer"]["complete"]:
        raise RuntimeError(f"Incomplete transfer experiment. Inspect {path}")
    print(report["gpu"])
    for row in report["summary"]:
        print(row["shape"], f"block {row['block_ms'] * 1000:.3f} us",
              f"vector {row['vector_ms'] * 1000:.3f} us",
              f"median block/vector {row['median_ratio']:.3f}x",
              f"vector faster {row['vector_wins']}/{report['transfer']['repeats']}")
