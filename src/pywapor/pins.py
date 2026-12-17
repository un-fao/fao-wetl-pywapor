"""A project folder's pins: which revision of each recipe it was made with.

A bare recipe name is its latest revision, and what "latest" is moves with
pywapor. A folder of stores should not: the first time a recipe is used in a
folder its revision is written to ``<folder>/pywapor.json``, and from then on
a bare name there is that revision, whatever pywapor is installed. Moving on
is something asked for (``Project.upgrade_recipes``).

    {"format": 1,
     "recipes": {"L3-se_root": 1, "L3-etlook": 1},
     "custom": {"L3-etlook@1+custom.1a2b3c4d": {...the recipe in full...}},
     "history": [{"at": "2026-12-14T15:40:00+00:00", "pywapor": "4.0.0",
                  "pinned": {"L3-se_root": 1}}]}

``custom`` keeps every custom recipe the folder was run with, in full: it is
released nowhere, so this is the one place it can be read back from.
Several projects can share a folder (other boxes, other periods); the pins
are the folder's, one revision a recipe.
"""

from __future__ import annotations

import datetime
import json
import os

from typing import Mapping

FILE = "pywapor.json"
FORMAT = 1


def path(folder: str | os.PathLike) -> str:
    return os.path.join(os.fspath(folder), FILE)


def read(folder: str | os.PathLike) -> dict:
    """The folder's ``pywapor.json``, or an empty one."""
    try:
        with open(path(folder), encoding="utf8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {"format": FORMAT, "recipes": {}, "custom": {}, "history": []}
    if data.get("format") != FORMAT:
        raise ValueError(
            f"{path(folder)} has format {data.get('format')!r}: this pywapor reads "
            f"format {FORMAT}. It was written by a later pywapor"
        )
    data.setdefault("recipes", {})
    data.setdefault("custom", {})
    data.setdefault("history", [])
    return data


def pinned(folder: str | os.PathLike) -> dict[str, int]:
    """``{recipe: revision}`` the folder pins."""
    return {name: int(revision) for name, revision in read(folder)["recipes"].items()}


def _write(folder: str | os.PathLike, data: Mapping) -> None:
    os.makedirs(os.fspath(folder), exist_ok=True)
    scratch = path(folder) + ".writing"
    with open(scratch, "w", encoding="utf8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    os.replace(scratch, path(folder))


def _note(data: dict, what: str, changed: Mapping) -> None:
    from . import __version__

    data["history"].append({
        "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "pywapor": __version__,
        what: dict(changed),
    })


def note(folder: str | os.PathLike, what: str, record: Mapping) -> None:
    """Add an entry to the folder's history: what was done, when, by which pywapor."""
    data = read(folder)
    _note(data, what, record)
    _write(folder, data)


def pin(folder: str | os.PathLike, revisions: Mapping[str, int],
        custom: Mapping[str, Mapping] | None = None) -> dict[str, int]:
    """Pin the recipes of ``revisions`` the folder does not pin yet; the folder's pins after it.

    A recipe the folder pins at another revision is refused, with both
    numbers: one revision a recipe in a folder. ``custom`` are the custom
    recipes in use, ``{label: recipe JSON}``, kept in full.
    """
    data = read(folder)
    have = {name: int(revision) for name, revision in data["recipes"].items()}
    clashes = {name: (have[name], int(revision)) for name, revision in revisions.items()
               if name in have and have[name] != int(revision)}
    if clashes:
        raise PinError(folder, clashes)
    new = {name: int(revision) for name, revision in revisions.items() if name not in have}
    kept = {label: recipe for label, recipe in (custom or {}).items() if label not in data["custom"]}
    if not new and not kept:
        return have
    data["recipes"].update(new)
    data["custom"].update(kept)
    if new:
        _note(data, "pinned", new)
    _write(folder, data)
    return {**have, **new}


def move(folder: str | os.PathLike, revisions: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    """Set the folder's pins to ``revisions``; ``{recipe: (from, to)}`` for those that moved."""
    data = read(folder)
    moved = {name: (int(data["recipes"][name]), int(revision))
             for name, revision in revisions.items()
             if name in data["recipes"] and int(data["recipes"][name]) != int(revision)}
    if moved:
        data["recipes"].update({name: to for name, (_, to) in moved.items()})
        _note(data, "moved", {name: list(pair) for name, pair in moved.items()})
        _write(folder, data)
    return moved


class PinError(ValueError):
    """A revision asked for in a folder that pins another."""

    def __init__(self, folder, clashes: Mapping[str, tuple[int, int]]):
        self.clashes = dict(clashes)
        lines = "; ".join(f"{name}: the folder has revision {have}, the recipe set asks for {want}"
                          for name, (have, want) in clashes.items())
        super().__init__(
            f"{os.fspath(folder)} was made with other revisions ({lines}). A folder holds "
            f"one revision a recipe: leave the revision out to go on with the folder's, call "
            f"Project.upgrade_recipes() to move the folder to the latest, or use another folder"
        )
