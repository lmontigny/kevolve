import contextlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from urllib.parse import urlparse

from scripts.project_status import build, read_stages, render


EXAMPLE_PLAN = """# Test plan

| Stage | Milestone | State | Goal |
| --- | --- | --- | --- |
| 1 | Search | Complete | Generate candidates. |
| 2 | Compile & verify | In progress | A & B <check> |
| 3 | Timing | Planned | Compare kernels. |

## Details
"""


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

    def test_only_plan_controls_current_focus_and_stages(self) -> None:
        (self.root / "PLAN.md").write_text(EXAMPLE_PLAN)
        markdown, page = render(self.root)
        self.assertEqual(markdown, (self.root / "STATUS.md").read_text())
        self.assertIn("M2</span>", page)
        self.assertIn("Search</h3><span>Complete", page)
        self.assertIn("Compile &amp; verify</h3><span>In progress", page)
        self.assertIn("Timing</h3><span>Planned", page)
        self.assertIn("<h2>Compile &amp; verify</h2>", page)
        self.assertEqual(page.count("A &amp; B &lt;check&gt;"), 2)
        self.assertEqual(page.count('class="active"'), 1)
        self.assertEqual(render(self.root), (markdown, page))

    def test_dashboard_and_site_link_to_the_public_tracker(self) -> None:
        tracker = "https://github.com/lmontigny/kevolve/issues/15"
        dashboard = (self.root / "STATUS.md").read_text(encoding="utf-8")
        parser = LinkCollector()
        parser.feed(self.index.read_text(encoding="utf-8"))
        self.assertIn(f"]({tracker})", dashboard)
        self.assertIn(tracker, parser.references)
        self.assertIn("](PLAN.md)", dashboard)
        self.assertIn("https://github.com/lmontigny/kevolve/blob/main/PLAN.md", parser.references)

    def test_reject_ambiguous_or_malformed_plans(self) -> None:
        for plan in (
            "", EXAMPLE_PLAN * 2,
            EXAMPLE_PLAN.replace("| 2 |", "| 4 |"),
            EXAMPLE_PLAN.replace("In progress", "Complete"),
            EXAMPLE_PLAN.replace("Planned", "In progress"),
            EXAMPLE_PLAN.replace("Complete", "Planned"),
            EXAMPLE_PLAN.replace("Compare kernels.", ""),
            EXAMPLE_PLAN.replace("| 3 |", "\n| 3 |"),
        ):
            with self.subTest(plan=plan), self.assertRaisesRegex(ValueError, "PLAN.md"):
                read_stages(plan)

    def test_status_cannot_duplicate_planning_fields(self) -> None:
        source = self.root / "status.json"
        data = json.loads(source.read_text())
        for field in ("milestone", "roadmap", "next"):
            source.write_text(json.dumps({**data, field: "duplicate"}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "PLAN.md"):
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
        stages = read_stages((self.root / "PLAN.md").read_text())
        self.assertEqual(page.count('class="roadmap-index"'), len(stages))
        status = json.loads((self.root / "status.json").read_text())
        self.assertIn(status["summary"], normalized)
        self.assertIn("mock_cost_units", normalized)
        self.assertIn("--generator rmsnorm", normalized)
        self.assertIn("__shfl_xor_sync", normalized)
        self.assertIn("variants/block.cu", normalized)
        self.assertIn("docs/modal-t4.md", page)
        self.assertIn("docs/modal-h100-b200.md", page)
        self.assertIn("docs/feedback-search.md", page)
        self.assertIn("docs/rmsnorm-transfer.md", page)
        self.assertIn("docs/rmsnorm-baselines.md", page)
        self.assertIn("docs/rmsnorm-profile.md", page)
        self.assertIn("docs/kernel-optimization-landscape.md#7-where-kevolve-stands", page)
        self.assertIn("docs/rmsnorm-source-edits.md", page)
        self.assertIn("PLAN.md#python-kernel-dsls", page)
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
