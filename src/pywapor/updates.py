"""Whether PyPI has a newer pywapor: one look a session, at the first :class:`pywapor.Project`.

A newer release is a warning in the log, with what the release says of itself:
the first paragraph under its heading in ``CHANGELOG.md``, which is part of the
description that PyPI has of it. Anything else is silent: no connection, an
answer that cannot be read, a development version. ``PYWAPOR_NO_UPDATE_CHECK=1``
in the environment turns the check off.
"""

from __future__ import annotations

import logging
import os
import re
import textwrap

log = logging.getLogger(__name__)

URL = "https://pypi.org/pypi/pywapor/json"
OFF = "PYWAPOR_NO_UPDATE_CHECK"
TIMEOUT = 2.0                              # seconds, to connect and for the answer

_checked = False


def check() -> None:
    """Warn when PyPI has a newer pywapor than this one. Looks once a session, and never raises."""
    global _checked
    if _checked or os.environ.get(OFF, "").strip().lower() not in ("", "0", "false", "no"):
        return
    _checked = True
    from . import __version__

    try:
        text = message(__version__)
    except Exception as error:             # a check that fails is no reason to stop, or to worry, anyone
        log.debug("no update check: %s", error)
        return
    if text:
        log.warning("%s", text)


def message(installed: str) -> str | None:
    """What to tell someone who has version ``installed``: ``None`` when there is nothing newer."""
    from packaging.version import Version

    if Version(installed).is_devrelease:   # a checkout: git says what is new
        return None
    info = _latest()
    latest = info["version"]               # the newest final release: PyPI passes over pre-releases
    if Version(latest) <= Version(installed):
        return None
    about = summary(info.get("description") or "", latest)
    return " ".join(filter(None, [
        f"pywapor {latest} is available, this is {installed}.",
        about,
        "Update with `pip install --upgrade pywapor`.",
        "Project folders stay at the recipe revisions they use until you call project.upgrade_recipes().",
    ]))


def summary(description: str, version: str) -> str:
    """The first paragraph under ``version``'s heading in the changelog, on one line, or ``""``."""
    section = re.search(rf"^## {re.escape(version)}(?!\S).*\n((?:(?!## ).*(?:\n|\Z))*)", description.replace("\r\n", "\n"),
                        flags=re.MULTILINE)
    if section is None:
        return ""
    first = section[1].strip().split("\n\n")[0]
    if re.match(r"#|\||[-*] ", first):     # a heading, a table or a list: no paragraph
        return ""
    return textwrap.shorten(first, 300, placeholder=" ...")


def _latest() -> dict:
    """PyPI's record of the latest release."""
    import requests

    answer = requests.get(URL, timeout=TIMEOUT)
    answer.raise_for_status()
    return answer.json()["info"]
