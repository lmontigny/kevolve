# kevolve website

GitHub Pages hosts the [public site](https://www.lmontigny.com/kevolve/).
The old private preview is independent of this deployment.

- [PLAN.md](../PLAN.md) is the only place to edit the plan. The website
  reads the stage table and uses the active row's goal as the current focus.
  Give the table its own section. Keep the header and separator, consecutive
  stage numbers and plain text cells. Use one `In progress` row between
  `Complete` and `Planned` rows.
- [status.json](../status.json) holds results, limitations, validation and
  the date they were reviewed. It generates [STATUS.md](../STATUS.md).
- The kernel panels use escaped excerpts from `kernels/rmsnorm/candidate.cu`
  and `kernels/rmsnorm/variants/block.cu`. If the surrounding code changes,
  update the excerpt boundaries in `scripts/project_status.py`.

From the repository root with Python 3.10 or later, run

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
