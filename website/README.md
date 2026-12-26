# kevolve website

This directory contains the buildless static project website. The deployable
output is committed under `dist/`; no package installation or build step is
required.

Project state remains authoritative in the repository:

- `../PROJECT.md` defines the stable project scope.
- `../PLAN.md` defines milestones and exit criteria.
- `../STATUS.md` records the current state, next task, and blockers.

The website summarizes those files for visitors. Update `STATUS.md` first, then
keep the corresponding website status section in sync in the same pull request.

The hosted site is configured through `.openai/hosting.json`.
