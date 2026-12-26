from html.parser import HTMLParser
from pathlib import Path
import unittest
from urllib.parse import urlparse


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
        self.site = repository / "website" / "dist"
        self.index = self.site / "index.html"

    def test_local_assets_exist(self) -> None:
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
        self.assertIn("No GPU performance result is claimed yet", normalized)
        self.assertIn("illustrative", normalized)


if __name__ == "__main__":
    unittest.main()
