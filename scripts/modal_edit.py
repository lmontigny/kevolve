"""Opt-in source-edit experiment. Run with modal run --detach -m scripts.modal_edit."""

import json
from pathlib import Path
import sys
import tempfile
import uuid

import modal

from scripts.modal_compare import DIGEST, MODEL, cpu_model, image
from scripts.modal_rmsnorm import TARGETS, gpu_environment


app = modal.App("kevolve-edit")
WORKER = dict(image=image, cpu=4, memory=8192, timeout=180, retries=0, max_containers=1,
              block_network=True, restrict_modal_access=True, single_use_containers=True)


def run_experiment(root: Path, output: Path, arch: str | None) -> dict:
    from kevolve.engine import EvolutionConfig, EvolutionEngine
    from kevolve.evaluator import CudaEvaluator, MockEvaluator
    from kevolve.history import JsonHistoryStore
    from kevolve.models import Candidate
    from kevolve.ollama import OllamaEditor
    from kevolve.rmsnorm_edit import RmsnormEditGenerator

    workload = root / "kernels/rmsnorm"
    template = (workload / "variants/block.cu").read_text(encoding="utf-8")
    generator = RmsnormEditGenerator(template, OllamaEditor(MODEL))
    evaluator = (CudaEvaluator(architecture=arch, seed=0, benchmark_rmsnorm=True)
                 if arch else MockEvaluator(seed=0))

    def run(name: str, initial: Candidate, iterations: int = 0) -> dict:
        engine = EvolutionEngine(
            generator=generator, evaluator=evaluator,
            history_store=JsonHistoryStore(output / f"{name}.json"),
            config=EvolutionConfig(iterations=iterations),
        )
        return engine.run(
            initial, workload=workload, run_id=name,
            mutation_config={"generator": "rmsnorm-edit", "seed": 0, "ollama_model": MODEL},
        ).history.to_dict()

    result = {"complete": False, "mock": arch is None}
    if arch:
        noop = (root / "tests/fixtures/rmsnorm_noop.cu").read_text()
        control = result["control"] = run("control", Candidate.from_source(noop))
        attempt = control["attempts"][0]
        if (attempt["status"] != "incorrect" or control["final_population"]
                or attempt["evaluation"]["feedback"].get("benchmark") != "not_run"):
            return result
    history = result["search"] = run("search", Candidate.from_source(generator.baseline), 3)
    verified = [a for a in history["attempts"] if a["status"] == "success"]
    if len(verified) < 2:
        return result
    if arch:
        # Repeat all accepted edits and their parent in reverse order, outside selection.
        result["repeats"] = []
        for attempt in reversed(verified):
            candidate = Candidate.from_source(attempt["candidate"]["source"])
            repeated = run(f"repeat-{candidate.candidate_id}", candidate)
            result["repeats"].append(repeated)
            if repeated["attempts"][0]["status"] != "success":
                return result
    result["complete"] = True
    return result


@app.function(**WORKER)
def preview() -> dict:
    return worker(None)


@app.function(gpu=TARGETS["H100"][0], **WORKER)
def measure() -> dict:
    return worker("H100")


def worker(gpu: str | None) -> dict:
    sys.path.insert(0, "/work/src")
    result = gpu_environment(gpu) if gpu else {"version": 1}
    with tempfile.TemporaryDirectory() as tmp, cpu_model() as metadata:
        result["editor"] = metadata
        result.update(run_experiment(Path("/work"), Path(tmp), result.get("architecture")))
    return result


@app.local_entrypoint()
def main(mock: bool = False, resume: str = "") -> None:
    call = modal.FunctionCall.from_id(resume) if resume else (preview if mock else measure).spawn()
    print(f"Retrieve this run with --resume {call.object_id}", flush=True)
    result = call.get()
    if result.get("editor", {}).get("digest") != DIGEST:
        raise ValueError("unexpected source-edit report")
    result["function_call"] = call.object_id
    path = Path(".kevolve/modal") / f"edits-{uuid.uuid4().hex}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path}")
    for item in result.get("search", {}).get("attempts", []):
        if item["status"] == "success":
            label = "mock_cost_units" if result["mock"] else "rmsnorm_median_ms"
            print(item["candidate"]["candidate_id"], label, item["evaluation"]["score"])
        else:
            print(item["status"], item["error"] or "")
    if not result["complete"]:
        raise RuntimeError(f"No confirmed source edit. Inspect {path}")
