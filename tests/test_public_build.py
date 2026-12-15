"""tools/public_build.py on a small repository made here: what it keeps, trims, mends and reports."""

import importlib.util
import json
import subprocess
import sys

from pathlib import Path

import pytest

TOOL = Path(__file__).parent.parent / "tools" / "public_build.py"
spec = importlib.util.spec_from_file_location("public_build", TOOL)
public_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public_build)

FILES = {
    "pyproject.toml": """
[project]
name = "lib"
version = "0"

[project.optional-dependencies]
fast = ["numba"]
secret = ["hush"]

[tool.thing]
key = 1
""",
    "README.md": "lib reads things.\n",
    "notes/plan.md": "not for anyone\n",
    "src/lib/__init__.py": '''"""lib."""
from .sources import open_source, hidden
from .sources.hidden import Hidden
from . import tables

__all__ = ["open_source", "Hidden", "hidden", "tables"]
''',
    "src/lib/sources/__init__.py": '''from . import open_source, hidden

# By name.
BACKENDS = {
    "open": open_source,
    "hidden": hidden,
}
''',
    "src/lib/sources/open_source.py": '''def _only_for_other():
    return 1


def shared():
    return 2


class Open:
    """Reads the open thing."""
    size = shared()


class Other:
    """Reads another thing."""
    size = _only_for_other() + shared()


READERS = [
    Open,
    Other,
]
''',
    "src/lib/sources/hidden.py": "class Hidden:\n    pass\n",
    "src/lib/tables.py": '''VARIABLES = {
    # --- used ---
    "rain": "mm",
    # --- of the hidden model ---
    "quiet_rate": "1",
    "quiet_depth": "m",
}
LOGINS = {"open": 1, "hush": 2}


def unit(name="rain"):
    return VARIABLES[name]
''',
    "src/lib/catalog.json": json.dumps({"products": {"open.a": {}, "open.b": {}, "hush.a": {}}}, indent=1),
}

RULES = """
[package]
keep = ["pyproject.toml", "README.md", "src/lib/*.py", "src/lib/catalog.json",
        "src/lib/sources/__init__.py", "src/lib/sources/open_source.py"]
extras = ["fast"]

[json."src/lib/catalog.json"]
at = "products"
keep = ["open.*"]

[python."src/lib/sources/open_source.py"]
classes = ["Open"]

[python."src/lib/__init__.py"]
docstring = '''
lib, the open part.

Two lines.
'''

[python."src/lib/tables.py"]
mentioned = ["VARIABLES"]
entries = { LOGINS = ["open"] }
"""


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "lib"
    for name, text in {**FILES, "public.toml": RULES}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def staged(repo, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    return public_build.stage(repo, None, work)


def test_only_what_is_listed_is_kept(repo, tmp_path):
    public, kept, *_ = staged(repo, tmp_path)
    assert kept == ["README.md", "pyproject.toml", "src/lib/__init__.py", "src/lib/catalog.json",
                    "src/lib/sources/__init__.py", "src/lib/sources/open_source.py", "src/lib/tables.py"]
    assert sorted(p.relative_to(public).as_posix() for p in public.rglob("*") if p.is_file()) == kept


def test_the_python_left_still_imports_and_no_longer_names_what_went(repo, tmp_path):
    public, *_ = staged(repo, tmp_path)
    done = subprocess.run([sys.executable, "-c", "import lib, lib.sources as s\n"
                           "print(lib.__all__, sorted(s.BACKENDS), lib.tables.unit(), lib.tables.LOGINS,"
                           " s.open_source.READERS == [s.open_source.Open])\n"
                           "print(sorted(n for n in vars(s.open_source) if not n.startswith('__')))"],
                          cwd=public / "src", capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0] == "['open_source', 'tables'] ['open'] mm {'open': 1} True"
    assert lines[1] == "['Open', 'READERS', 'shared']"                 # the class, and the helper only it used, went
    assert (public / "src/lib/__init__.py").read_text().startswith('"""lib, the open part.\n\nTwo lines.\n"""\nfrom')
    tables = (public / "src/lib/tables.py").read_text()
    assert "hush" not in tables and "quiet" not in tables and "hidden" not in tables and "# --- used ---" in tables


def test_catalogue_keys_and_extras_are_trimmed(repo, tmp_path):
    public, *_ = staged(repo, tmp_path)
    assert list(json.loads((public / "src/lib/catalog.json").read_text())["products"]) == ["open.a", "open.b"]
    pyproject = (public / "pyproject.toml").read_text()
    assert "numba" in pyproject and "hush" not in pyproject and "[tool.thing]" in pyproject


def test_a_text_is_worded_anew_in_the_public_copy_only(repo, tmp_path):
    (repo / "public.toml").write_text(RULES + '\n[text."README.md".replace]\n"reads things" = "reads"\n')
    public, *_ = staged(repo, tmp_path)
    assert (public / "README.md").read_text() == "lib reads.\n" and (repo / "README.md").read_text() == FILES["README.md"]
    (repo / "README.md").write_text("Nothing of the kind.\n")
    with pytest.raises(SystemExit, match="does not hold"):
        public_build.stage(repo, None, _fresh(tmp_path))


def test_nothing_leaks_until_a_kept_file_names_what_was_left_out(repo, tmp_path):
    public, kept, private, exact, left = staged(repo, tmp_path)
    assert {"hidden", "Hidden", "hush.a", "hush", "Other"} <= private and {"quiet_rate", "quiet_depth"} <= exact
    assert public_build.leaks(public, private, exact) == [] and left == []
    # A module's name counts in any case and inside a longer name; a table's entry only as the whole name.
    (repo / "README.md").write_text("The HIDDEN source.\nhidden_reader too.\nquiet_rate_max is fine.\nquiet_rate is not.\n")
    public, kept, private, exact, left = public_build.stage(repo, None, _fresh(tmp_path))
    assert public_build.leaks(public, private, exact) == ["README.md:1: HIDDEN", "README.md:2: hidden",
                                                          "README.md:4: quiet_rate"]


def test_a_name_used_after_its_import_went_is_reported(repo, tmp_path):
    (repo / "src/lib/tables.py").write_text(FILES["src/lib/tables.py"] + '''

def late():
    from .sources import hidden
    return hidden.Hidden()
''')
    *_, left = staged(repo, tmp_path)
    assert len(left) == 1 and left[0].startswith("src/lib/tables.py:") and left[0].endswith(": hidden")


def test_an_import_from_another_librarys_public_tree(repo, tmp_path):
    public, *_ = staged(repo, tmp_path)
    user = tmp_path / "user"
    files = {"pyproject.toml": "[project]\nname = 'user'\nversion = '0'\n",
             "public.toml": "[package]\nkeep = ['pyproject.toml', 'src/user/*.py']\n",
             "src/user/__init__.py": "def check():\n    from lib.sources import open_source, hidden\n"
                                     "    return open_source.Open, hidden.Hidden\n"}
    for name, text in files.items():
        (user / name).parent.mkdir(parents=True, exist_ok=True)
        (user / name).write_text(text)
    subprocess.run(["git", "init", "-q", str(user)], check=True)
    *_, left = public_build.stage(user, None, _fresh(tmp_path), [public])
    assert left == ["src/user/__init__.py:3: hidden"]


def test_a_rule_that_matches_nothing_is_an_error(repo, tmp_path):
    (repo / "public.toml").write_text(RULES.replace('classes = ["Open"]', 'classes = ["Open", "Gone"]'))
    with pytest.raises(SystemExit, match="has no classes"):
        staged(repo, tmp_path)


def _fresh(tmp_path):
    work = tmp_path / f"work{len(list(tmp_path.iterdir()))}"
    work.mkdir()
    return work
