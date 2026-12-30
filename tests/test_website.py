import contextlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from urllib.parse import urlparse

from scripts.project_status import build, render


class LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.references: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attribute = "href" if tag in {"a", "link"} else "src" if tag == "script" else None
        if attribute is None:
            return
        values = dict(attrs)
        if values.get(attribute):
            self.references.append(values[attribute])


class WebsiteTests(unittest.TestCase):
    def setUp(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in (
            "status.json", "PLAN.md", "website/index.template.html", "website/styles.css",
            "kernels/rmsnorm/candidate.cu", "kernels/rmsnorm/variants/block.cu",
        ):
            target = self.root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(repository / name, target)
        self.site = self.root / "public"
        build(self.root, check=False, site=self.site)
        self.index = self.site / "index.html"

    def test_stale_status_fails_without_rewriting_or_publishing(self) -> None:
        self.assertEqual(build(self.root, check=True), 0)
        dashboard = self.root / "STATUS.md"
        dashboard.write_text("stale")
        with contextlib.redirect_stderr(io.StringIO()):
            result = build(self.root, check=True, site=self.root / "stale")
        self.assertEqual(result, 1)
        self.assertEqual(dashboard.read_text(), "stale")
        self.assertFalse((self.root / "stale").exists())

    def test_milestone_and_next_step_flow_to_both_outputs(self) -> None:
        source = self.root / "status.json"
        data = json.loads(source.read_text())
        data["milestone"] = 4
        data["next"] = ["A & B <check>"]
        source.write_text(json.dumps(data))
        markdown, page = render(self.root)
        self.assertIn("## Milestone 4 — Compiler feedback", markdown)
        self.assertIn("A & B <check>", markdown)
        self.assertIn("A &amp; B &lt;check&gt;", page)
        self.assertIn("Compiler feedback</h3><span>In progress", page)
        self.assertEqual(page.count('class="active"'), 1)
        self.assertEqual(render(self.root), (markdown, page))

    def test_dashboard_and_site_link_to_the_public_tracker(self) -> None:
        tracker = "https://github.com/lmontigny/kevolve/issues/15"
        dashboard = (self.root / "STATUS.md").read_text(encoding="utf-8")
        parser = LinkCollector()
        parser.feed(self.index.read_text(encoding="utf-8"))
        self.assertIn(f"]({tracker})", dashboard)
        self.assertIn(tracker, parser.references)

    def test_plan_and_status_must_agree(self) -> None:
        plan = self.root / "PLAN.md"
        plan.write_text(plan.read_text().replace("## Milestone 2", "## Milestone 7"))
        with self.assertRaisesRegex(ValueError, "milestone numbers"):
            render(self.root)

    def test_local_assets_exist(self) -> None:
        self.assertEqual({p.name for p in self.site.iterdir()}, {"index.html", "styles.css"})
        parser = LinkCollector()
        parser.feed(self.index.read_text(encoding="utf-8"))

        missing = []
        for reference in parser.references:
            parsed = urlparse(reference)
            if parsed.scheme or parsed.netloc or reference.startswith("#"):
                continue
            target = self.site / parsed.path
            if not target.is_file():
                missing.append(reference)
        self.assertEqual(missing, [])

    def test_homepage_contains_plan_example_and_evidence_boundary(self) -> None:
        page = self.index.read_text(encoding="utf-8")
        normalized = " ".join(page.split())
        self.assertIn("RMSNorm: from one thread per row", normalized)
        self.assertIn("Local search foundation", normalized)
        self.assertIn("Reproducible benchmarks", normalized)
        status = json.loads((self.root / "status.json").read_text())
        self.assertIn(status["summary"], normalized)
        self.assertIn("mock_cost_units", normalized)
        self.assertIn("--generator rmsnorm", normalized)
        self.assertIn("__shfl_xor_sync", normalized)
        self.assertIn("variants/block.cu", normalized)
        self.assertIn("docs/modal-t4.md", page)
        self.assertIn("docs/modal-h100-b200.md", page)
        self.assertIn("docs/paired-search.md", page)
        self.assertIn("docs/rmsnorm-source-edits.md", page)
        self.assertIn("docs/python-kernel-dsls.md", page)
        self.assertIn("--gpu B200 --iterations 3", normalized)
        self.assertIn("modal run scripts/modal_rmsnorm.py", normalized)
        self.assertNotIn("Measure · planned", normalized)

    def test_site_uses_escaped_repository_kernel_source(self) -> None:
        kernel = self.root / "kernels/rmsnorm/variants/block.cu"
        kernel.write_text(kernel.read_text().replace("if constexpr", "// <example>\n    if constexpr"))
        _, page = render(self.root)
        self.assertIn("// &lt;example&gt;", page)
        self.assertNotIn("<example>", page)


if __name__ == "__main__":
    unittest.main()
