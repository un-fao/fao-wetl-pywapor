"""Build the public sdist and wheel of a library from its allowlist.

    python tools/public_build.py /path/to/lazy-dino --version 0.1.0            # the tag v0.1.0
    python tools/public_build.py /path/to/lazy-dino --worktree --no-build      # the files as they are: a check

lazy-dino, cubit, surflux and the xr packages live in private repos, and
what pywapor needs of them goes to PyPI: the parts the recipes use, nothing
else, and nothing that says what else there is. Each repo has a
``public.toml`` naming what is public. This script

1. exports the repo at the tag (``git archive``; ``--worktree`` takes the
   files as they are, tracked or new, for a check before there is a tag);
2. keeps the files ``public.toml`` lists, and of those trims what it says
   to trim: the keys of a JSON catalogue, the classes of a module, the
   entries of a table, the extras of ``pyproject.toml``;
3. mends the Python that is left: an import of a module or a name that is
   gone goes, and with it that name in ``__all__`` and in the tables that
   listed it, and the helpers only the trimmed classes used. ``--with`` the
   public tree of a library it imports from does the same for those imports;
4. looks for leaks: the names of what was left out (modules, classes, table
   and catalogue keys) are derived here, from the repo, and searched for in
   what is kept. They are written down nowhere; ``public.toml`` lists only
   what is public and is itself not kept. A name that is still used after
   its import went is reported too;
5. builds the sdist and the wheel from that tree, with the version given
   (setuptools-scm would put every tracked file in an sdist built from the
   repo), and checks that they hold no file the tree does not.

``public.toml``::

    [package]
    keep = ["pyproject.toml", "LICENSE", "src/lazy_dino/*.py",
            "src/lazy_dino/databases/cdse/**"]        # globs from the repo's root; /** takes a folder whole
    extras = ["cds"]                                  # of pyproject's optional dependencies; all when left out
    allow = ["index"]                                 # derived names that are fine to see (words in common use)
    use = { "README.md" = "README.public.md" }        # a kept file whose text comes from another file of the repo

    [text."src/cubit/variables.json"]
    replace = { "as the notes say" = "" }             # every one of these texts by the other, wherever the file has it

    [json."src/cubit/variables.json"]
    at = "products"                                   # the mapping to trim; the file's top level when left out
    keep = ["sentinel-2*", "viirs.snpp"]              # globs over its keys

    [python."src/lazy_dino/databases/lsasaf/lsasaf.py"]
    classes = ["LSASAF_MDIDSSF"]                      # of its top-level classes, these and their bases
    tables = ["HOSTS"]                                # of its top-level dicts and lists, these
    entries = { PRODUCTS = ["MDIDSSF"] }              # of the table PRODUCTS, these keys (or items of a list)
    mentioned = ["VARIABLES"]                         # of the table VARIABLES, the keys the kept code names
    docstring = "..."                                 # in place of the module's own, where that tells of the rest

Exits 1 when something leaks, a name is left dangling, or a built archive
holds a file it should not. Nothing is uploaded here.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

from pathlib import Path


# -- the tree ----------------------------------------------------------------------------------------------------------

def export(repo: Path, ref: str | None, into: Path) -> None:
    """The repo's files at ``ref`` in ``into``; with no ref, the files as they are (tracked or new, not ignored)."""
    if ref is not None:
        archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", ref],
                                 check=True, capture_output=True).stdout
        with tempfile.TemporaryFile() as handle:
            handle.write(archive)
            handle.seek(0)
            with tarfile.open(fileobj=handle) as tar:
                tar.extractall(into, filter="data")
        return
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            check=True, capture_output=True).stdout.decode().split("\0")
    for name in filter(None, listed):
        source = repo / name
        if source.is_file():
            target = into / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def matches(path: str, patterns: list[str]) -> bool:
    """Whether a repo path is on the list: ``a/*.py`` stays in its folder, ``a/**`` takes everything below."""
    for pattern in patterns:
        if pattern.endswith("/**"):
            if path.startswith(pattern[:-2]):
                return True
        elif path.count("/") == pattern.count("/") and fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def package_roots(kept: list[str]) -> list[str]:
    """The folders that hold the top-level packages (``src``)."""
    inits = {str(Path(f).parent) for f in kept if f.endswith("/__init__.py")}
    return sorted({str(Path(folder).parent) for folder in inits if str(Path(folder).parent) not in inits})


def module_of(path: str, roots: list[str]) -> str | None:
    """``src/pkg/a/b.py`` as ``pkg.a.b``; an ``__init__.py`` as its package."""
    for root in roots:
        if path.startswith(root + "/") and path.endswith(".py"):
            parts = path[len(root) + 1:-3].split("/")
            return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
    return None


# -- Python source, edited by whole statements -------------------------------------------------------------------------

BLOCKS = ("body", "orelse", "finalbody")


class Source:
    """A module's text, edited by whole lines."""

    def __init__(self, text: str):
        self.lines = text.split("\n")
        self.edits: list[tuple[int, int, list[str]]] = []          # [first, last) line indices, replacement
        self.lost: set[str] = set()                                 # names this module no longer imports or defines

    def tree(self) -> ast.Module:
        tree = ast.parse("\n".join(self.lines))
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                child.parent = node
        return tree

    def _span(self, node: ast.AST) -> tuple[int, int]:
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        before = self.lines[first - 1][:node.col_offset] if first == node.lineno else ""
        after = self.lines[node.end_lineno - 1][node.end_col_offset:]
        if before.strip() or not re.fullmatch(r"\s*;?\s*(#.*)?", after):
            raise SystemExit(f"cannot edit line {node.lineno}: it holds more than one statement")
        return first - 1, node.end_lineno

    def drop(self, node: ast.stmt) -> None:
        """Take a statement out; ``pass`` in its place when it was all its block held."""
        parent = getattr(node, "parent", None)
        alone = any(getattr(parent, block, None) == [node] for block in BLOCKS) if parent is not None else False
        first, last = self._span(node)
        while first and self.lines[first - 1].startswith(" " * node.col_offset + "#"):
            first -= 1                                                # the comment right above it is about it
        self.edits.append((first, last, [" " * node.col_offset + "pass"] if alone else []))

    def replace(self, node: ast.stmt, new: ast.stmt) -> None:
        first, last = self._span(node)
        self.edits.append((first, last, [" " * node.col_offset + line for line in ast.unparse(new).split("\n")]))

    def drop_lines(self, first: int, last: int) -> None:
        self.edits.append((first - 1, last, []))

    def apply(self) -> bool:
        changed = bool(self.edits)
        for first, last, new in sorted(self.edits, key=lambda edit: -edit[0]):
            self.lines[first:last] = new
        self.edits = []
        return changed

    def text(self) -> str:
        return re.sub(r"\n{4,}", "\n\n\n", "\n".join(self.lines))


def bound_names(body: list[ast.stmt]) -> set[str]:
    """The names a module's top level binds, conditional ones included."""
    names: set[str] = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        else:
            for block in BLOCKS:
                names |= bound_names(getattr(node, block, None) or [])
            for handler in getattr(node, "handlers", []):
                names |= bound_names(handler.body)
    return names


def root_name(node: ast.AST) -> str | None:
    """``a`` of ``a``, ``a.b.c`` and ``a.b(...)``."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def literal_of(statement: ast.stmt) -> tuple[str | None, ast.AST | None]:
    """``(name, value)`` of a top-level ``name = value`` (annotated or not)."""
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
        return statement.targets[0].id, statement.value
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.value is not None:
        return statement.target.id, statement.value
    return None, None


def trim_literal(source: Source, statement: ast.stmt, value: ast.AST, gone) -> list[ast.AST]:
    """Drop the items of a list, tuple, set or dict literal that ``gone`` says are gone; the keys or items dropped."""
    if isinstance(value, ast.Dict):
        items = [(k, v) for k, v in zip(value.keys, value.values)]
        lost = [i for i, (k, v) in enumerate(items) if k is not None and (gone(k) or gone(v))]
        spans = [(items[i][0], items[i][1]) for i in lost]
        dropped = [items[i][0] for i in lost]
    elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        lost = [i for i, element in enumerate(value.elts) if gone(element)]
        spans = [(value.elts[i], value.elts[i]) for i in lost]
        dropped = [value.elts[i] for i in lost]
    else:
        return []
    if not lost:
        return []

    def own_lines(first: ast.AST, last: ast.AST) -> bool:              # an item on lines of its own
        before = source.lines[first.lineno - 1][:first.col_offset]
        after = source.lines[last.end_lineno - 1][last.end_col_offset:]
        return not before.strip() and re.fullmatch(r"\s*,?\s*(#.*)?", after) is not None

    if all(own_lines(a, b) for a, b in spans):
        going = {line for a, b in spans for line in range(a.lineno, b.end_lineno + 1)}
        for a, b in spans:
            source.drop_lines(a.lineno, b.end_lineno)
        # A comment that heads only items that go, goes with them.
        inside = range(value.lineno + 1, value.end_lineno)
        comment = [line for line in inside if source.lines[line - 1].strip().startswith("#")]
        for line in comment:
            if line - 1 in comment:
                continue                                              # the head of a run of comment lines
            run = [line]
            while run[-1] + 1 in comment:
                run.append(run[-1] + 1)
            below = []
            for other in range(run[-1] + 1, value.end_lineno):
                if other in comment:
                    break
                if source.lines[other - 1].strip():
                    below.append(other)
            if below and all(other in going for other in below):
                source.drop_lines(run[0], run[-1])
        return dropped
    copy = ast.parse(ast.unparse(statement)).body[0]                   # the statement rewritten on one line
    target = copy.value
    if isinstance(target, ast.Dict):
        keep = [i for i in range(len(items)) if i not in lost]
        target.keys, target.values = [target.keys[i] for i in keep], [target.values[i] for i in keep]
    else:
        target.elts = [element for i, element in enumerate(target.elts) if i not in lost]
    source.replace(statement, copy)
    return dropped


def loaded(tree: ast.AST, skip: ast.AST | None = None) -> set[str]:
    """The names read anywhere in ``tree``, but for what is inside ``skip``."""
    inside = {id(n) for n in ast.walk(skip)} if skip is not None else set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            and id(n) not in inside}


def exported(tree: ast.Module) -> set[str]:
    for statement in tree.body:
        name, value = literal_of(statement)
        if name == "__all__" and isinstance(value, (ast.List, ast.Tuple)):
            return {e.value for e in value.elts if isinstance(e, ast.Constant)}
    return set()


def trim_module(source: Source, rules: dict, where: str, used_elsewhere) -> tuple[set[str], set[str]]:
    """What ``public.toml`` says of one module; the classes that went, and the other names that went."""
    gone_classes: set[str] = set()
    removed: set[str] = set()
    if "docstring" in rules:                                          # the module's, where its own tells of what is left out
        first = source.tree().body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)):
            raise SystemExit(f"public.toml: {where} has no docstring to replace")
        text = rules["docstring"].strip()
        if '"""' in text or "\\" in text:
            raise SystemExit(f"public.toml: the docstring for {where} cannot hold three quotes or a backslash")
        lines = ('"""' + text).split("\n")
        source.edits.append((first.lineno - 1, first.end_lineno, [*lines, '"""'] if len(lines) > 1 else [lines[0] + '"""']))
        source.apply()
    before = source.tree()
    if "classes" in rules:
        classes = {n.name: n for n in before.body if isinstance(n, ast.ClassDef)}
        keep = set(rules["classes"])
        if keep - set(classes):
            raise SystemExit(f"public.toml: {where} has no classes {sorted(keep - set(classes))}")
        frontier = list(keep)
        while frontier:                                               # and what they inherit from
            for base in classes[frontier.pop()].bases:
                for name in (n.id for n in ast.walk(base) if isinstance(n, ast.Name)):
                    if name in classes and name not in keep:
                        keep.add(name)
                        frontier.append(name)
        for name, node in classes.items():
            if name not in keep:
                source.drop(node)
                gone_classes.add(name)
    if "tables" in rules:
        tables = {literal_of(s)[0]: s for s in before.body
                  if isinstance(literal_of(s)[1], (ast.Dict, ast.List, ast.Tuple, ast.Set))}
        tables.pop("__all__", None)
        if set(rules["tables"]) - set(tables):
            raise SystemExit(f"public.toml: {where} has no tables {sorted(set(rules['tables']) - set(tables))}")
        for name, node in tables.items():
            if name not in rules["tables"]:
                source.drop(node)
                removed.add(name)
    for table in rules.get("mentioned", []):
        found = False
        for statement in before.body:
            name, value = literal_of(statement)
            if name != table or not isinstance(value, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                continue
            found = True
            items = value.keys if isinstance(value, ast.Dict) else value.elts
            around = "\n".join(source.lines[:statement.lineno - 1] + source.lines[statement.end_lineno:])

            def unused(word: str) -> bool:                            # by this module outside the table, and by the others
                return not re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", around) \
                    and not used_elsewhere(word)

            dropped = trim_literal(source, statement, value, lambda node: isinstance(node, ast.Constant)
                                   and isinstance(node.value, str) and any(node is item for item in items)
                                   and unused(node.value))
            removed |= {str(node.value) for node in dropped}
        if not found:
            raise SystemExit(f"public.toml: {where} has no table {table}")
    for table, keys in rules.get("entries", {}).items():
        found = False
        for statement in before.body:
            name, value = literal_of(statement)
            if name != table or not isinstance(value, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                continue
            found = True
            items = value.keys if isinstance(value, ast.Dict) else value.elts
            have = {k.value for k in items if isinstance(k, ast.Constant)}
            if set(keys) - have:
                raise SystemExit(f"public.toml: {table} in {where} has no {sorted(set(keys) - have)}")
            dropped = trim_literal(source, statement, value, lambda node: isinstance(node, ast.Constant)
                                   and node.value in have - set(keys) and any(node is item for item in items))
            removed |= {str(node.value) for node in dropped}
        if not found:
            raise SystemExit(f"public.toml: {where} has no table {table}")
    if not source.apply():
        return gone_classes, removed
    source.lost |= gone_classes | removed                             # so that what still names them is mended or reported
    # What only the trimmed parts used goes with them: a helper, a constant.
    def binds(statement: ast.stmt) -> frozenset[str]:
        if isinstance(statement, (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)):
            return frozenset(bound_names([statement]))
        return frozenset()

    originals = {binds(statement): statement for statement in before.body if binds(statement)}
    for _ in range(50):
        tree = source.tree()
        keep_names = exported(tree)
        orphans = []
        for statement in tree.body:
            names = binds(statement)
            if not names or names & keep_names or any(name.startswith("__") for name in names):
                continue
            original = originals.get(names)
            if original is None or not names & loaded(before, skip=original):
                continue                                              # nothing here used it before either
            if names & loaded(tree, skip=statement) or any(used_elsewhere(name) for name in names):
                continue
            orphans.append(statement)
        if not orphans:
            break
        for statement in orphans:
            source.drop(statement)
            removed.update(binds(statement))
        source.apply()
    source.lost |= removed
    return gone_classes, removed


def mend(source: Source, module: str, is_package: bool, exports: dict[str, set[str]], packages: set[str]) -> bool:
    """One pass over a module: drop what refers to modules and names that are gone. Whether anything changed.

    ``exports`` is what each public module binds, of this library and of the public trees it was given;
    ``packages`` their top-level names. Imports of anything else are left alone.
    """
    tree = source.tree()

    def absolute(node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        base = module.split(".") if is_package else module.split(".")[:-1]
        base = base[:len(base) - (node.level - 1)]
        return ".".join(base + ([node.module] if node.module else []))

    def ours(name: str) -> bool:
        return name.split(".")[0] in packages

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = absolute(node)
            if not ours(target):
                continue
            keep = [alias for alias in node.names
                    if f"{target}.{alias.name}" in exports                         # a submodule
                    or (target in exports and target != module                     # (a package imports only those of itself)
                        and (alias.name == "*" or alias.name in exports[target]))]
        elif isinstance(node, ast.Import):
            keep = [alias for alias in node.names if not ours(alias.name) or alias.name in exports]
        else:
            continue
        if len(keep) == len(node.names):
            continue
        source.lost |= {(alias.asname or alias.name).split(".")[0] for alias in node.names if alias not in keep}
        if keep:
            new = (ast.ImportFrom(module=node.module, names=keep, level=node.level)
                   if isinstance(node, ast.ImportFrom) else ast.Import(names=keep))
            source.replace(node, new)
        else:
            source.drop(node)
    if source.apply():
        return True                                                   # the lines moved: come back for the rest

    bound = bound_names(tree.body)
    lazy = "__getattr__" in bound                                     # then __all__ may name what it serves unbound
    gone = source.lost - bound
    for statement in tree.body:
        name, value = literal_of(statement)
        if value is None:
            continue
        if name == "__all__":
            trim_literal(source, statement, value, lambda node: isinstance(node, ast.Constant)
                         and node.value not in bound and (not lazy or node.value in source.lost))
        else:
            trim_literal(source, statement, value, lambda node: root_name(node) in gone)
    return source.apply()


def dangling(source: Source) -> list[tuple[int, str]]:
    """``(line, name)`` where a name is still read after its import or its definition went."""
    tree = source.tree()
    rebound = bound_names(tree.body)
    for node in ast.walk(tree):                                       # bound in any scope: an argument, a local
        if isinstance(node, ast.arg):
            rebound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            rebound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            rebound |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            rebound.add(node.name)
    gone = source.lost - rebound - set(dir(builtins))
    return sorted({(n.lineno, n.id) for n in ast.walk(tree)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in gone})


# -- the names of what was left out ---------------------------------------------------------------------------------

def classes_in(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf8"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    return {n.name for n in tree.body if isinstance(n, ast.ClassDef)}


def words(key: str) -> set[str]:
    """A catalogue key and what it has before its last dot: ``viirs.snpp`` is a name, and so is ``viirs``."""
    return {key, key.rsplit(".", 1)[0]}


def naming(private: set[str], exact: set[str]) -> re.Pattern | None:
    """The pattern that finds a private name in a line; see :func:`leaks` for the two kinds."""
    def alternatives(names):
        return "|".join(sorted(map(re.escape, names), key=len, reverse=True))

    parts = []
    if private:
        parts.append(r"(?<![A-Za-z0-9])(?i:" + alternatives(private) + r")(?![A-Za-z0-9])")
    if exact:
        parts.append(r"(?<![A-Za-z0-9_])(?:" + alternatives(exact) + r")(?![A-Za-z0-9_])")
    return re.compile("(" + "|".join(parts) + ")") if parts else None


def leaks(tree: Path, private: set[str], exact: set[str]) -> list[str]:
    """``file:line: name`` for every private name found in the kept files.

    ``private`` names (a module, a class, a catalogue key) count wherever they are a word, in any case and
    inside a longer identifier too (``laads`` in ``LAADS_VARIABLES``). ``exact`` names (an entry of a table)
    count only as the whole identifier: a variable's name is often the start of another's.
    """
    pattern = naming(private, exact)
    if pattern is None:
        return []
    found = []
    for path in sorted(p for p in tree.rglob("*") if p.is_file()):
        hit = pattern.search(path.relative_to(tree).as_posix())
        if hit:
            found.append(f"{path.relative_to(tree).as_posix()}: {hit.group(1)} (in the file's name)")
        try:
            text = path.read_text(encoding="utf8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.split("\n"), 1):
            for name in sorted({match.group(1) for match in pattern.finditer(line)}):
                found.append(f"{path.relative_to(tree).as_posix()}:{number}: {name}")
    return found


# -- staging -----------------------------------------------------------------------------------------------------------

def stage(repo: Path, ref: str | None, work: Path,
          others: list[Path] = ()) -> tuple[Path, list[str], set[str], set[str], list[str]]:
    """The public tree of ``repo``: ``(folder, its files, the private names, the private table entries,
    the names left dangling)``."""
    everything, public = work / "everything", work / "public"
    everything.mkdir()
    export(repo, ref, everything)
    if not (everything / "public.toml").is_file():
        raise SystemExit(f"{repo.name} has no public.toml" + (f" at {ref}" if ref else ""))
    rules = tomllib.loads((everything / "public.toml").read_text(encoding="utf8"))   # the list as it was at the tag
    package = rules["package"]
    files = sorted(p.relative_to(everything).as_posix() for p in everything.rglob("*") if p.is_file())
    kept = [f for f in files if matches(f, package["keep"]) and f != "public.toml"]
    for pattern in package["keep"]:
        if not any(matches(f, [pattern]) for f in files):
            raise SystemExit(f"public.toml: nothing matches {pattern!r}")
    for name in kept:
        (public / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(everything / name, public / name)
    for name, other in package.get("use", {}).items():
        if name not in kept or not (everything / other).is_file():
            raise SystemExit(f"public.toml: use {name!r} = {other!r} needs a kept file and a file of the repo")
        shutil.copy2(everything / other, public / name)

    for name, rule in rules.get("text", {}).items():
        if name not in kept:
            raise SystemExit(f"public.toml: [text.{name!r}] is not a kept file")
        text = (public / name).read_text(encoding="utf8")
        for old, new in rule["replace"].items():
            if old not in text:
                raise SystemExit(f"public.toml: {name} does not hold {old!r}")
            text = text.replace(old, new)
        (public / name).write_text(text, encoding="utf8")

    roots = package_roots(kept)
    private: set[str] = set()
    exact: set[str] = set()
    public_words: set[str] = set()
    for name in kept:
        public_words |= {Path(name).stem, *Path(name).parts[:-1]}
    for name in set(files) - set(kept):                              # the package's own files that stay behind
        path = Path(name)
        if not any(name.startswith(root + "/") for root in roots) or any(p.endswith(".egg-info") for p in path.parts):
            continue
        if path.stem not in ("__init__", "__main__"):
            private.add(path.stem)
        private |= set(path.parts[:-1])
        if path.suffix == ".py":
            private |= classes_in(everything / name)

    for name, rule in rules.get("json", {}).items():
        if name not in kept:
            raise SystemExit(f"public.toml: [json.{name!r}] is not a kept file")
        data = json.loads((public / name).read_text(encoding="utf8"))
        holder, key = None, None
        mapping = data
        for key in filter(None, rule.get("at", "").split(".")):
            holder, mapping = mapping, mapping[key]
        keep = {k for k in mapping if any(fnmatch.fnmatchcase(k, pattern) for pattern in rule["keep"])}
        for pattern in rule["keep"]:
            if not any(fnmatch.fnmatchcase(k, pattern) for k in mapping):
                raise SystemExit(f"public.toml: no key of {name} matches {pattern!r}")
        for k in mapping:
            (public_words if k in keep else private).update(words(k))
        trimmed = {k: v for k, v in mapping.items() if k in keep}
        if holder is None:
            data = trimmed
        else:
            holder[key] = trimmed
        text = (public / name).read_text(encoding="utf8")
        indent = len(re.search(r"\n( *)\S", text).group(1)) if re.search(r"\n( *)\S", text) else None
        (public / name).write_text(json.dumps(data, indent=indent, ensure_ascii=False) + "\n", encoding="utf8")

    if "extras" in package:
        trim_extras(public / "pyproject.toml", set(package["extras"]))

    sources = {name: Source((public / name).read_text(encoding="utf8"))
               for name in kept if module_of(name, roots)}

    def used_elsewhere(word: str, but: str) -> bool:
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])")
        return any(pattern.search("\n".join(source.lines)) for name, source in sources.items() if name != but)

    for name, module_rules in rules.get("python", {}).items():
        if name not in sources:
            raise SystemExit(f"public.toml: [python.{name!r}] is not a kept module")
        classes, entries = trim_module(sources[name], module_rules, name, lambda word: used_elsewhere(word, name))
        private |= classes
        exact |= entries
        for keys in module_rules.get("entries", {}).values():
            public_words.update(map(str, keys))

    foreign: dict[str, set[str]] = {}                                 # what the public trees of other libraries bind
    for tree in others:
        theirs = sorted(path.relative_to(tree).as_posix() for path in tree.rglob("*.py"))
        for name in theirs:
            module = module_of(name, package_roots(theirs))
            if module:
                foreign[module] = bound_names(ast.parse((tree / name).read_text(encoding="utf8")).body)
    for _ in range(100):                                              # a name gone from one module is gone from those that import it
        exports = {module_of(name, roots): bound_names(source.tree().body) for name, source in sources.items()}
        exports.update(foreign)
        packages = {module.split(".")[0] for module in exports}
        changed = False
        for name, source in sources.items():
            changed |= mend(source, module_of(name, roots), name.endswith("__init__.py"), exports, packages)
        if not changed:
            break
    else:
        raise SystemExit("the imports do not settle")
    left = []
    for name, source in sources.items():
        text = source.text()
        try:
            compile(text, name, "exec")
        except SyntaxError as error:
            raise SystemExit(f"{name}:{error.lineno}: no longer Python after the trim: {error.msg}")
        (public / name).write_text(text, encoding="utf8")
        left += [f"{name}:{line}: {word}" for line, word in dangling(source)]
        public_words |= bound_names(source.tree().body)

    # A name that is public somewhere else too is no secret: a module called "base", a class two packages have.
    fine = public_words | set(package.get("allow", ())) | {module_of(n, roots).split(".")[0] for n in sources}
    private = {name for name in private - fine if len(name) >= 3}
    exact = {name for name in exact - fine - private if len(name) >= 3}

    # A heading inside a trimmed table that names what was left out ("# --- the hidden model ---" above
    # entries the kept code shares with it) goes: it is a comment, and no longer true of what it heads.
    pattern = naming(private, exact)
    for name, module_rules in rules.get("python", {}).items():
        tables = {*module_rules.get("mentioned", ()), *module_rules.get("entries", {})}
        if pattern is None or not tables:
            continue
        source = sources[name]
        for statement in source.tree().body:
            if literal_of(statement)[0] in tables:
                for line in range(statement.lineno, statement.end_lineno + 1):
                    text = source.lines[line - 1]
                    if text.strip().startswith("#") and pattern.search(text):
                        source.drop_lines(line, line)
        if source.apply():
            (public / name).write_text(source.text(), encoding="utf8")
    return public, kept, private, exact, left


def trim_extras(pyproject: Path, keep: set[str]) -> None:
    """Keep only the optional-dependency groups ``keep`` names."""
    text = pyproject.read_text(encoding="utf8")
    have = tomllib.loads(text).get("project", {}).get("optional-dependencies", {})
    if keep - set(have):
        raise SystemExit(f"public.toml: pyproject.toml has no extras {sorted(keep - set(have))}")
    out, section, skipping = [], None, False
    for line in text.split("\n"):
        header = re.match(r"\s*\[(.+?)\]\s*$", line)
        if header:
            section, skipping = header.group(1), False
        elif section == "project.optional-dependencies":
            start = re.match(r"\s*([A-Za-z0-9_.-]+)\s*=", line)
            if start:
                skipping = start.group(1) not in keep
            if skipping:
                continue
        out.append(line)
    pyproject.write_text("\n".join(out), encoding="utf8")
    assert set(tomllib.loads("\n".join(out))["project"].get("optional-dependencies", {})) == keep


# -- the build ---------------------------------------------------------------------------------------------------------

def build(public: Path, kept: list[str], version: str, out: Path) -> list[str]:
    """Build sdist and wheel from the public tree; what they hold that the tree does not."""
    name = tomllib.loads((public / "pyproject.toml").read_text(encoding="utf8"))["project"]["name"]
    env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": version,
           f"SETUPTOOLS_SCM_PRETEND_VERSION_FOR_{re.sub(r'[-_.]+', '_', name).upper()}": version}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    done = subprocess.run([sys.executable, "-m", "build", "--sdist", "--wheel", "--outdir", str(out), str(public)],
                          env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"the build failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    roots = package_roots(kept)
    in_wheel = {f[len(root) + 1:] for f in kept for root in roots if f.startswith(root + "/")}
    problems = []
    for archive in sorted(out.iterdir()):
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as wheel:
                held = [n for n in wheel.namelist() if ".dist-info/" not in n]
            problems += [f"{archive.name}: {n}" for n in held if n not in in_wheel]
            missing = in_wheel - set(held)
            problems += [f"{archive.name}: lacks {n}" for n in sorted(missing)]
        elif archive.name.endswith(".tar.gz"):
            with tarfile.open(archive) as sdist:
                held = [m.name.split("/", 1)[1] for m in sdist.getmembers() if m.isfile() and "/" in m.name]
            problems += [f"{archive.name}: {n}" for n in held
                         if n not in kept and n not in ("PKG-INFO", "setup.cfg") and ".egg-info/" not in n]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("repo", type=Path)
    parser.add_argument("--version", help="the version to build; its tag is v<version> unless --ref says otherwise")
    parser.add_argument("--ref", help="the commit or tag to export")
    parser.add_argument("--worktree", action="store_true", help="take the files as they are instead of a commit")
    parser.add_argument("--no-build", action="store_true", help="stage and check only")
    parser.add_argument("--out", type=Path, help="where the archives go (default: <repo>/dist-public)")
    parser.add_argument("--tree", type=Path, help="copy the public tree here, to look at or to test against")
    parser.add_argument("--with", dest="others", type=Path, action="append", default=[], metavar="TREE",
                        help="the public tree of a library this one imports from (as --tree wrote it), so that "
                             "an import of what that library keeps to itself is caught here; may be repeated")
    options = parser.parse_args()

    repo = options.repo.resolve()
    ref = None if options.worktree else options.ref or (f"v{options.version}" if options.version else None)
    if ref is None and not options.worktree:
        parser.error("give --version, --ref or --worktree")
    if not options.no_build and not options.version:
        parser.error("a build needs --version")
    with tempfile.TemporaryDirectory() as work:
        public, kept, private, exact, left = stage(repo, ref, Path(work), options.others)
        found = leaks(public, private, exact)
        print(f"{repo.name}: {len(kept)} files kept; {len(private) + len(exact)} names of what was left out looked for")
        for line in left:
            print(f"  dangling  {line}")
        for line in found:
            print(f"  leak      {line}")
        if options.tree:
            shutil.rmtree(options.tree, ignore_errors=True)
            shutil.copytree(public, options.tree)
        problems: list[str] = []
        if not options.no_build:
            problems = build(public, kept, options.version, (options.out or repo / "dist-public").resolve())
            for line in problems:
                print(f"  archive   {line}")
    if found or left or problems:
        print(f"{repo.name}: {len(found)} leak(s), {len(left)} dangling name(s), "
              f"{len(problems)} file(s) wrong in the archives")
        return 1
    print(f"{repo.name}: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
