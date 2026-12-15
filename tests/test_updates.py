"""The update check: what it says, when it is silent, and that it never stops a project."""

import logging
import tomllib

from pathlib import Path

import pytest

import pywapor

from pywapor import updates

from .conftest import BOX, PERIOD

ROOT = Path(__file__).resolve().parents[1]
DESCRIPTION = """# pywapor

About pywapor.

# Changelog

## 4.1.0

Adds level 2 recipes, and fixes
the radiation at high latitudes.

### New

- Much.

## 4.0.10

### New

- A list only.

## 4.0.1

Older news.
"""


@pytest.fixture
def pypi(monkeypatch):
    """PyPI's answer, to be changed by a test, and the calls made for it. This is 4.0.0."""
    class PyPI:
        info = {"version": "4.1.0", "description": DESCRIPTION}
        calls = 0

        def latest(self):
            self.calls += 1
            if isinstance(self.info, Exception):
                raise self.info
            return self.info

    fake = PyPI()
    monkeypatch.delenv(updates.OFF, raising=False)
    monkeypatch.setattr(updates, "_checked", False)
    monkeypatch.setattr(updates, "_latest", fake.latest)
    monkeypatch.setattr(pywapor, "__version__", "4.0.0")
    return fake


def test_a_project_warns_once_of_a_newer_release(pypi, folder, caplog):
    pywapor.Project(folder, BOX, PERIOD)
    pywapor.Project(folder, BOX, PERIOD)
    (record,) = [r for r in caplog.records if r.name == "pywapor.updates"]
    assert record.levelno == logging.WARNING and pypi.calls == 1
    text = record.getMessage()
    assert "pywapor 4.1.0 is available, this is 4.0.0." in text
    assert "Adds level 2 recipes, and fixes the radiation at high latitudes." in text
    assert "Much" not in text and "pip install --upgrade pywapor" in text


@pytest.mark.parametrize("installed, latest, newer", [
    ("4.0.0", "4.0.0", False),
    ("4.1.0rc1", "4.0.0", False),          # a pre-release is ahead of the latest final one
    ("4.1.0rc1", "4.1.0", True),
    ("4.0.9", "4.0.10", True),             # numbers, not text
    ("4.0.0.dev0", "4.1.0", False),        # a checkout
    ("4.0.1.dev3+gabc1234", "4.1.0", False),
])
def test_only_a_newer_release_is_told(pypi, installed, latest, newer):
    pypi.info = {"version": latest, "description": ""}
    assert (updates.message(installed) is not None) == newer


@pytest.mark.parametrize("answer", [ConnectionError("offline"), {}, {"version": "not a version"}])
def test_a_check_that_fails_is_silent(pypi, folder, caplog, answer):
    pypi.info = answer
    pywapor.Project(folder, BOX, PERIOD)
    assert pypi.calls == 1 and not [r for r in caplog.records if r.levelno >= logging.INFO]


def test_the_check_can_be_turned_off(pypi, monkeypatch, caplog):
    monkeypatch.setenv(updates.OFF, "1")
    updates.check()
    assert pypi.calls == 0 and not caplog.records
    monkeypatch.setenv(updates.OFF, "0")
    updates.check()
    assert pypi.calls == 1


def test_the_request_has_a_timeout(monkeypatch):
    import requests

    asked = {}

    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return {"info": {"version": "4.1.0"}}

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: asked.update(kwargs, url=url) or Answer())
    assert updates._latest() == {"version": "4.1.0"}
    assert asked == {"url": updates.URL, "timeout": updates.TIMEOUT}


def test_the_summary_is_the_releases_first_paragraph():
    assert updates.summary(DESCRIPTION, "4.0.1") == "Older news."
    assert updates.summary(DESCRIPTION.replace("\n", "\r\n"), "4.0.1") == "Older news."
    assert updates.summary(DESCRIPTION, "4.0.10") == ""          # a list only
    assert updates.summary(DESCRIPTION, "4.0") == ""             # not there
    assert updates.summary("", "4.1.0") == ""
    assert updates.summary("## 4.2.0 (2027-01-01)\n\nDated.", "4.2.0") == "Dated."
    assert len(updates.summary("## 4.2.0\n\n" + "word " * 200, "4.2.0")) <= 300


def test_the_changelog_is_in_what_pypi_shows():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    readme = project["tool"]["setuptools"]["dynamic"]["readme"]
    assert "readme" in project["project"]["dynamic"] and readme["file"] == ["README.md", "CHANGELOG.md"]
    assert updates.summary((ROOT / "CHANGELOG.md").read_text(encoding="utf8"), "4.0.0")
