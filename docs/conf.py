"""Sphinx configuration: the README, the API from the docstrings, the example scripts.

Built by ``build_docs.sh`` in the repository's root, which ``tag_release.sh``
runs with the version it is about to tag (``PYWAPOR_DOCS_VERSION``).
"""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "pywapor"
author = "FAO"
copyright = "2026, FAO"
# The version is the one being tagged. A build outside a release has none to
# show: the checkout's own is a guess until there is a tag.
release = version = os.environ.get("PYWAPOR_DOCS_VERSION", "")

extensions = ["sphinx.ext.autodoc", "myst_parser"]
exclude_patterns = ["_build", ".venv", "requirements.txt"]

# The API page: members in the order of the source, types beside the description.
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_class_signature = "mixed"
# pywapor.collect hands on what lazy-dino has and looks there when its names are
# listed. Only its own docstring is shown, so an empty stand-in does where
# lazy-dino is not installed.
try:
    import lazy_dino  # noqa: F401
except ImportError:
    import types

    sys.modules["lazy_dino"] = types.ModuleType("lazy_dino")
    sys.modules["lazy_dino.credentials"] = types.ModuleType("lazy_dino.credentials")
    sys.modules["lazy_dino"].credentials = sys.modules["lazy_dino.credentials"]

# The README and the changelog are Markdown, with tables.
myst_heading_anchors = 2

html_theme = "furo"
html_title = f"pywapor {release}" if release else "pywapor (development version)"
