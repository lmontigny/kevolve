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

- [ ] Reviewed `status.json` and updated progress, date and next task where needed.
- [ ] Regenerated `STATUS.md` with `python3 scripts/project_status.py` if needed.
- [ ] `PLAN.md` is updated if milestone scope or status changed.
- [ ] Real hardware, toolchain, and workload details are recorded for any GPU result.
