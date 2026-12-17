"""The documentation's sources name what there is: every public name and every example."""

from pathlib import Path

import pywapor

ROOT = Path(__file__).resolve().parents[1]


def test_every_public_name_is_on_the_api_page():
    page = (ROOT / "docs" / "api.rst").read_text(encoding="utf8")
    names = [name for name in pywapor.__all__ if not name.startswith("_")]
    assert [name for name in names if f":: pywapor.{name}\n" not in page.replace("()\n", "\n")] == []


def test_every_example_is_on_the_examples_page():
    page = (ROOT / "docs" / "examples.rst").read_text(encoding="utf8")
    scripts = sorted(path.name for path in (ROOT / "examples").glob("*.py"))
    assert scripts and [name for name in scripts if f"../examples/{name}\n" not in page] == []
