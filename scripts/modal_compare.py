"""Optional H100 or B200 search experiment. Add --three-way to isolate compiler feedback."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
from typing import Iterator
from urllib.request import urlopen
import uuid

import modal

from scripts.modal_rmsnorm import IMAGE, TARGETS, gpu_environment, with_sources


app = modal.App("kevolve-compare")
MODEL = "qwen2.5-coder:1.5b"
DIGEST = "d7372fd828518a4d38b1eb196c673c31a85f2ed302b3d1e406c4c2d1b64a0668"
OLLAMA = "0.13.5"
ARCHIVE = "41fb93ff8be35e4d2d22bafd1c42b487efb15b766076d976766bd1ee4db3f8e2"
image = (
    modal.Image.from_registry(IMAGE, add_python="3.12")
    .apt_install("curl", "ca-certificates")
    .run_commands(
        f"curl -fsSL --retry 2 https://github.com/ollama/ollama/releases/download/"
        f"v{OLLAMA}/ollama-linux-amd64.tgz -o /tmp/ollama.tgz && "
        f"echo '{ARCHIVE}  /tmp/ollama.tgz' | sha256sum -c - && "
        "tar xzf /tmp/ollama.tgz -C /usr --exclude='*cuda*' --exclude='*vulkan*' && "
        "rm /tmp/ollama.tgz"
    )
    .env({"OLLAMA_MODELS": "/opt/models", "OLLAMA_CONTEXT_LENGTH": "8192"})
    .run_commands(
        "set -eu; export HOME=$(mktemp -d); ollama serve >/tmp/build.log 2>&1 & "
        "pid=$!; trap 'kill $pid' EXIT; sleep 2; "
        f"ollama pull {MODEL} >/tmp/pull.log 2>&1 || {{ tail -c 1000 /tmp/pull.log; exit 1; }}; "
        f"echo '{DIGEST}  /opt/models/manifests/registry.ollama.ai/library/"
        "qwen2.5-coder/1.5b' | sha256sum -c -"
    )
)
image = with_sources(image)


@contextmanager
def cpu_model() -> Iterator[dict]:
    from kevolve.ollama import OllamaSelector

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OLLAMA_NUM_PARALLEL": "1"}
    with subprocess.Popen(["ollama", "serve"], env=env) as server:
        try:
            for _ in range(60):
                if server.poll() is not None:
                    raise RuntimeError("Ollama exited at startup")
                try:
                    with urlopen("http://127.0.0.1:11434/api/version", timeout=1) as response:
                        version = json.load(response)["version"]
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("Ollama did not start")
            OllamaSelector(MODEL)("Return choice zero.", 1)
            with urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as response:
                model, = json.load(response)["models"]
            if version != OLLAMA or model["digest"] != DIGEST or model["size_vram"] != 0:
                raise RuntimeError("Expected the pinned model running on CPU")
            yield {"model": MODEL, "digest": DIGEST, "ollama": version, "device": "cpu"}
        finally:
            server.terminate()


@app.function(image=image, cpu=4, memory=8192, timeout=120, retries=0)
def preflight() -> dict:
    sys.path.insert(0, "/work/src")
    with cpu_model() as metadata:
        return metadata


@app.function(image=image, gpu=TARGETS["H100"][0], cpu=4, memory=8192,
              timeout=900, retries=0, max_containers=1, block_network=True,
              restrict_modal_access=True, single_use_containers=True)
def experiment(
    three_way: bool = False, vectorized: bool = False, legacy_order: bool = False,
    gpu: str = "H100",
) -> dict:
    sys.path.insert(0, "/work/src")
    from kevolve.comparison import compare
    from kevolve.ollama import OllamaSelector

    result = gpu_environment(gpu)
    with tempfile.TemporaryDirectory() as tmp, cpu_model() as metadata:
        result["selector"] = metadata
        result["comparison"] = compare(
            Path("/work"), Path(tmp), result["architecture"], MODEL, OllamaSelector(MODEL),
            three_way=three_way, vectorized=vectorized, legacy_order=legacy_order,
        )
    return result


@app.local_entrypoint()
def main(prepare_only: bool = False, resume: str = "", three_way: bool = False,
         vectorized: bool = False, legacy_order: bool = False, gpu: str = "H100") -> None:
    gpu = gpu.upper()
    if gpu not in ("H100", "B200"):
        raise ValueError("gpu must be H100 or B200")
    if prepare_only and resume:
        raise ValueError("use either --prepare-only or --resume")
    if prepare_only:
        print(preflight.remote())
        return
    if resume:
        call = modal.FunctionCall.from_id(resume)
    else:
        worker = experiment.with_options(gpu=TARGETS[gpu][0])
        call = worker.spawn(three_way, vectorized, legacy_order, gpu)
    print(f"Retrieve this run with --resume {call.object_id}", flush=True)
    result = call.get()
    if result.get("selector", {}).get("digest") != DIGEST or "comparison" not in result:
        raise ValueError("expected a kevolve comparison with the pinned selector")
    result["function_call"] = call.object_id
    path = Path(".kevolve/modal") / f"comparison-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    comparison = result["comparison"]
    if not comparison["complete"]:
        raise RuntimeError(f"Incomplete comparison. Inspect {path}")
    print_summary(comparison)


def print_summary(comparison: dict) -> None:
    """Compare each fresh winner timing with its own baseline measurement."""
    print("Proposal order:", comparison.get("proposal_order", "parent_distance"))
    groups = comparison["groups"] if "groups" in comparison else comparison["pairs"]
    for group in groups:
        for policy, trial in group["trials"].items():
            print(group["seed"], policy, trial["best_id"],
                  f"best {trial['best_ms'] * 1000:.3f} us",
                  f"repeat {trial['winner_repeat_ms'] * 1000:.3f} us",
                  f"baseline repeat {trial['baseline_repeat_ms'] * 1000:.3f} us")
    for policy in groups[0]["trials"]:
        trials = [group["trials"][policy] for group in groups]
        times = [trial["winner_repeat_ms"] * 1000 for trial in trials]
        ratios = [trial["baseline_repeat_ms"] / trial["winner_repeat_ms"] for trial in trials]
        print(f"{policy} confirmed median {median(times):.3f} us "
              f"(range {min(times):.3f} to {max(times):.3f} us), "
              f"median baseline/winner {median(ratios):.3f}x")
