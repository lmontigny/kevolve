## Summary

-

## Validation

- [ ] Focused tests pass.
- [ ] Full test suite passes.
- [ ] `git diff --check` passes.
- [ ] Mock data is not presented as GPU performance.
- [ ] Generated candidates cannot modify the fixed harness.

## Code review

- [ ] Review the diff for regressions and missing failure cases.
- [ ] Check that failed and unscored CUDA attempts stay in history and out of the population.
- [ ] For numerical changes, describe the reference, tolerances and hardware checks still pending.
- [ ] Review CI results and any new CodeQL findings.

## Project tracking

- [ ] Linked the relevant [tracker task](https://github.com/lmontigny/kevolve/issues/15)
      if applicable. Use `Refs #N` for stacked work and `Closes #N` when a PR into main completes it.
- [ ] Updated `PLAN.md` if priorities, scope or milestone state changed.
- [ ] Updated `status.json` for new evidence and regenerated `STATUS.md` with
      `python3 scripts/project_status.py` if needed.
- [ ] Real hardware, toolchain, and workload details are recorded for any GPU result.
