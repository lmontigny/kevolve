"""Fixed RMSNorm sources and offline policy comparisons on shared measurements."""

from hashlib import sha256
import math
from pathlib import Path
from statistics import median

from kevolve.comparison import PROPOSALS, START, balanced_order
from kevolve.models import Candidate
from kevolve.rmsnorm import RmsnormGenerator, TUNINGS
from kevolve.transfer import BLOCK_ID, VECTOR_ID


def sources(root: Path) -> dict[str, str]:
    """Only these reviewed device templates may enter the library benchmark."""
    directory = root / "kernels/rmsnorm/variants"
    block, vector = [(directory / name).read_bytes() for name in ("block.cu", "vector.cu")]
    if (sha256(block).hexdigest() != "ab46a8fbf3c58b679c03438d4b30d54e4717af0df2c8361c9789c45329d0119b"
            or sha256(vector).hexdigest() != "16cbe20ee5a34b63625a8a2187cd72465dec67eb0c21bc2c8b24db56bc611987"):
        raise ValueError("unreviewed RMSNorm template")
    generator = RmsnormGenerator(vector.decode())
    code = [RmsnormGenerator(block.decode()).source_for(START)]
    code.extend(generator.source_for(tuning) for tuning in TUNINGS)
    result = {Candidate.from_source(src).candidate_id: src for src in code}
    if list(result)[0] != BLOCK_ID or VECTOR_ID not in result or len(result) != 33:
        raise ValueError("unexpected baseline or vector space")
    return result


def historical_choices(report: dict, gpu: str) -> dict[str, list[list[str]]]:
    """Extract IDs only. Historical scores and candidate code are never loaded on the GPU."""
    comparison = report["comparison"]
    if (report["requested_gpu"] != gpu or comparison["version"] != 3
            or comparison["complete"] is not True
            or comparison["proposal_template"] != "vector"
            or comparison["proposal_order"] != "balanced"
            or comparison["initial_id"] != BLOCK_ID
            or [group["seed"] for group in comparison["groups"]] != list(range(6))):
        raise ValueError("expected a matching completed balanced vector search")
    choices = {
        policy: [
            [attempt["candidate"]["candidate_id"]
             for attempt in group["trials"][policy]["history"]["attempts"][1:]]
            for group in comparison["groups"]
        ] for policy in ("timing", "compiler")
    }
    for trials in choices.values():
        for batch in trials:
            if len(batch) != PROPOSALS or not all(
                isinstance(key, str) and len(key) == 16 and set(key) <= set("0123456789abcdef")
                for key in batch
            ) or len(set(batch)) != PROPOSALS:
                raise ValueError("invalid historical source IDs")
    return choices


def proposal_sets(ids: list[str], historical: dict[str, list[list[str]]]) -> dict:
    """Preselect six budgets before any latency is seen. Restore the sampler's RNG."""
    import numpy as np
    from kernel_tuner.searchspace import Searchspace

    space = Searchspace({"config": list(range(len(ids)))}, [], 1024)
    if sorted(space.list) != [(i,) for i in range(len(TUNINGS))]:
        raise ValueError("unexpected Kernel Tuner space")
    by_tuning = dict(zip(TUNINGS, ids))
    policies = {"seeded": [], "kernel_tuner": [], **historical}
    state = np.random.get_state()
    try:
        for seed in range(6):
            order = balanced_order(seed, vectorized=True)
            policies["seeded"].append([by_tuning[t] for t in order[:PROPOSALS]])
            np.random.seed(seed)
            sample = space.get_random_sample(PROPOSALS)
            policies["kernel_tuner"].append([ids[i] for i, in sample])
    finally:
        np.random.set_state(state)
    for trials in policies.values():
        if len(trials) != 6 or any(
            len(batch) != PROPOSALS or len(set(batch)) != PROPOSALS or not set(batch) <= set(ids)
            for batch in trials
        ):
            raise ValueError("expected four distinct vector proposals per seed")
    return policies


def select(screen: dict[str, float], policies: dict) -> dict[str, list[str]]:
    """Compare four-proposal budgets with the full grid, always allowing the block start."""
    if (len(screen) != 33 or BLOCK_ID not in screen
            or not all(math.isfinite(value) and value > 0 for value in screen.values())):
        raise ValueError("incomplete CUDA sweep")
    winners = {"grid": [min(screen, key=screen.get)]}
    for policy, trials in policies.items():
        winners[policy] = [min([BLOCK_ID, *batch], key=screen.get) for batch in trials]
    return winners


def summarize(case: dict) -> dict:
    """Use only fresh repeat measurements after selection."""
    if not case["complete"]:
        raise ValueError("incomplete comparison")
    times = {
        key: median(run[key]["median_ms"] for run in case["repeats"])
        for key in case["repeats"][0]
    }
    return {
        "shape": case["shape"], "repeat_ms": times,
        "policy_ms": {name: median(times[key] for key in ids)
                      for name, ids in case["winners"].items()},
    }
