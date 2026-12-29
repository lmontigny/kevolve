# kevolve website

GitHub Pages hosts the [public site](https://www.lmontigny.com/kevolve/).
The old private preview is independent of this deployment.

Project state remains authoritative in the repository:

- `../PROJECT.md` defines the stable project scope.
- `../PLAN.md` defines milestones and exit criteria.
- `../status.json` records the active milestone, progress, next tasks,
  blockers, validation and roadmap descriptions in milestone order.
- `../STATUS.md` is the generated dashboard. The website highlights the
  first next task and first blocker and links to the full list.
- The kernel panels use escaped excerpts from `kernels/rmsnorm/candidate.cu`
  and `kernels/rmsnorm/variants/block.cu`. If the surrounding code changes,
  update the excerpt boundaries in `scripts/project_status.py`.

Edit the data and review date when the facts change. Keep the milestone numbers
in the plan consecutive. From the repository root with Python 3.10 or later, run

```sh
python3 scripts/project_status.py --site website/dist
python3 -m http.server 4173 --bind 127.0.0.1 --directory website/dist
```

Commit the dashboard with the source changes. CI runs the generator in
`--check` mode to reject stale Markdown and builds a fresh site from
`index.template.html` and `styles.css`. Use relative links for local assets
so the site works under `/kevolve/`.

Only the GitHub Pages job for `main` can publish after tests and CodeQL
finish successfully. To republish, run the CI workflow manually on `main`.
