# Contributor instructions

These instructions apply to the whole repository.

## Scope and architecture

- Keep mutation generation, evaluation, evolutionary search, domain models, and
  persistence in separate modules with small interfaces.
- Preserve backend boundaries. CUDA-specific compilation and execution must not
  leak into the generic search engine.
- The active population contains successful, correct candidates only and never
  exceeds five entries.
- Record all attempted experiments, including mutation errors and evaluation
  failures.
- Keep candidate source separate from fixed harness files. Generated code must
  never modify, replace, or select the correctness or benchmark harness.
- Label mock results as mock data. Never describe mock scores as GPU timings or
  invent hardware benchmark results.

## Implementation

- Support Python 3.10 or later and prefer the standard library.
- Use type hints for public interfaces and dataclasses for simple domain data.
- Make deterministic behavior explicit through seeds or stable hashes.
- Use `pathlib.Path` for filesystem paths.
- Use JSON-compatible serialization with a version field for persistent data.
- Avoid frameworks, databases, global mutable registries, and hidden network
  access.

## Validation

- Add focused tests for new behavior and regression cases.
- Tests for generic search must run without CUDA, an NVIDIA GPU, or network
  access.
- Before completing a change, run the full test suite and review the diff for
  scope creep, unsafe generated-code boundaries, nondeterminism, and mislabeled
  performance data.
- Do not begin a later milestone while the current milestone has known failing
  tests or unresolved review findings.

## Repository hygiene

- Do not commit generated histories, build outputs, caches, or compiled CUDA
  artifacts.
- Preserve user changes and keep commits focused on the requested milestone.
- Check the [live roadmap](https://github.com/lmontigny/kevolve/issues/15) for
  dependencies before starting work. Keep #15 open as the public index.
- When creating a kevolve issue or PR with maintainer access, add it to the
  linked GitHub Project with `gh project item-add 4 --owner lmontigny --url URL`.
  Use Todo for planned issues and In Progress for open PRs. Link the relevant
  issue and milestone. Keep the review order in #15 current when dependencies change.
- Update `PROJECT.md` or `PLAN.md` when architectural decisions or milestone
  scope changes.
- When progress, validation, blockers or priorities change, update `status.json`
  and its review date. Run `python3 scripts/project_status.py` and commit
  `STATUS.md`. Keep milestone headings in `PLAN.md` aligned with the roadmap.
  The website uses the same data. Leave generated `website/dist/` out of Git.
