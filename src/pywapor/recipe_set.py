"""Recipe sets: which recipes are used.

A recipe set holds recipes, each at one revision::

    recipes = pywapor.RecipeSet.from_name("WaPOR3-L3-D")
    recipes = pywapor.RecipeSet.from_layers(["L3-T-D"])      # the recipes that make these layers
    recipes = pywapor.RecipeSet.from_recipes(["L3-etlook"])
    recipes = pywapor.RecipeSet.from_json("my_recipes.json")

    recipes.add_recipe("L3-ndvi_quality")
    recipes.remove_recipe("L3-etlook")               # and every recipe that reads it
    recipes.recipes                                  # {"L3-se_root": 1, ...}
    recipes.layers                                   # {"L3-RSM-D": "L3-se_root", ...}

**Revisions.** A recipe named without a revision is at the revision of the
project folder it is loaded into, where that folder has used the recipe
before, and at its latest otherwise (:mod:`pywapor.pins`). A recipe reads
another at one revision, and a set holds one revision a recipe: asking for
``L3-etlook`` at revision 1 has ``L3-se_root`` at the revision that one reads.

**Custom recipes.** ``params=`` changes model parameters, and a file
written with ``to_json(..., full=True)`` holds its recipes in full, to edit.
Either makes the recipe custom: labelled ``L3-etlook@1+custom.<hash>``, with
stores of its own. Removing a recipe or a slot does not: what is left has
the values it had.

A recipe set has no box or period, so one can be loaded into any number of
projects. ``project.load_recipe_set(recipes)`` makes it into that project's
plan, ``project.plan`` (:class:`pywapor.Plan`).
"""

from __future__ import annotations

import copy
import json
import os

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from . import recipe as _recipe
from .recipe import Recipe

FORMAT = 1


class RecipeSetError(ValueError):
    """A recipe set that does not hold together, or a name it does not have."""


@dataclass
class _Entry:
    """One recipe of a set, as it was asked for."""

    #: None: the folder's revision, or the latest.
    revision: int | None = None
    params: dict = field(default_factory=dict)
    #: A recipe in full, from a file: released or custom, as its hash says.
    data: dict | None = None


class RecipeSet:
    """Recipes, each at one revision; see the module's docstring."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._removed: list[str] = []
        #: The named set this is, while nothing was changed.
        self.name: str | None = None

    # -- making one ------------------------------------------------------------

    @staticmethod
    def from_name(name: str) -> "RecipeSet":
        """One of the named recipe sets (:func:`pywapor.recipe_sets`); ``WaPOR3-L3-D`` is the one of 4.0.0."""
        named = _recipe.index()["recipe_sets"]
        if name not in named:
            raise RecipeSetError(f"no recipe set {name!r}; there are {sorted(named)}")
        out = RecipeSet()
        for member in named[name]:
            out._add(member)
        out._check()
        out.name = name
        return out

    @staticmethod
    def from_recipes(names: Sequence[str] | str, *,
                     revisions: Mapping[str, int] | None = None,
                     params: Mapping[str, Mapping[str, Any]] | None = None) -> "RecipeSet":
        """These recipes and what they read.

        ``revisions`` is ``{name: revision}``
        and ``params`` ``{name: {parameter: value}}``, for any recipe of the
        set, those read included.
        """
        if isinstance(names, str):
            names = [names]
        revisions = {_recipe.known(k): int(v) for k, v in (revisions or {}).items()}
        params = {_recipe.known(k): dict(v) for k, v in (params or {}).items()}
        out = RecipeSet()
        for name in names:
            name = _recipe.known(name)
            out._add(name, revisions.get(name), params.get(name))
        for name in {*revisions, *params}:
            if name not in out._entries:
                raise RecipeSetError(
                    f"revisions/params name {name}, which is not in the recipe set: it has "
                    f"{sorted(out._entries)}"
                )
            out._add(name, revisions.get(name), params.get(name))
        out._check()
        return out

    @staticmethod
    def from_layers(layers: Sequence[str] | str, **kwargs) -> "RecipeSet":
        """The recipes that make these layers, and what those read.

        Takes ``revisions`` and ``params`` as :meth:`from_recipes`, by recipe.
        """
        layers = [layers] if isinstance(layers, str) else layers
        return RecipeSet.from_recipes(list(dict.fromkeys(_recipe.maker(x) for x in layers)), **kwargs)

    @staticmethod
    def from_json(source: str | os.PathLike | Mapping) -> "RecipeSet":
        """A recipe set from a file :meth:`to_json` wrote, edited or not."""
        if isinstance(source, Mapping):
            doc = source
        else:
            with open(source, encoding="utf8") as handle:
                doc = json.load(handle)
        if doc.get("format") != FORMAT or "recipes" not in doc:
            raise RecipeSetError(
                f"not a recipe set file of format {FORMAT}: format {doc.get('format')!r}, "
                f"keys {sorted(doc)}"
            )
        out = RecipeSet()
        for name, spec in doc["recipes"].items():
            if "recipe" in spec:
                data = copy.deepcopy(dict(spec["recipe"]))
                if data.get("recipe") != name:
                    raise RecipeSetError(f"the file has recipe {data.get('recipe')!r} under {name!r}")
                Recipe.from_data(data)                       # refuses what is not a recipe
                out._entries[name] = _Entry(data=data)
            else:
                revision = spec.get("revision")
                out._add(name, None if revision is None else int(revision), spec.get("params"),
                          reads=False)
        out._removed = [str(slot) for slot in doc.get("removed", ())]
        out._check()
        out.name = doc.get("name")
        return out

    # -- changing it -----------------------------------------------------------

    def add_recipe(self, name: str, revision: int | None = None,
                   params: Mapping[str, Any] | None = None) -> "RecipeSet":
        """Add a recipe and the recipes it reads.

        Again for a recipe the set has: its revision and parameters are set
        anew. ``params`` change model parameters and make the recipe custom.
        """
        self._apply(lambda: self._add(name, revision, params))
        return self

    def remove_recipe(self, name: str) -> list[str]:
        """Remove a recipe and every recipe that reads it; the names removed."""
        def remove() -> list[str]:
            target = self._has(name)
            gone = {target}
            while True:
                more = {other for other in self._entries
                        if other not in gone and set(self._read_names(other)) & gone}
                if not more:
                    break
                gone |= more
            for one in gone:
                del self._entries[one]
            self._removed = [s for s in self._removed if s.split("/", 1)[0] not in gone]
            return sorted(gone)

        return self._apply(remove)

    def remove_slot(self, slot: str) -> list[str]:
        """Leave a slot unbuilt, and everything made from it.

        ``slot`` is ``<recipe>/<stage>/<label>``, as :attr:`Plan.slots`
        lists them: ``"L3-etlook/dekads/derived:stored"``. Here the name is
        kept, and checked when the set is loaded into a project.
        """
        def remove() -> list[str]:
            self._split(slot)
            if slot not in self._removed:
                self._removed.append(slot)
            return [slot]

        return self._apply(remove)

    def to_json(self, path: str | os.PathLike | None = None, *, full: bool = False) -> dict:
        """The recipe set as JSON, written to ``path`` when one is given.

        Each recipe with its revision, so the file says the same later; a
        recipe with parameters changed with those, an edited one in full.
        ``full=True`` writes every recipe in full: the file to edit for a
        custom recipe, read back by :meth:`from_json`.
        """
        from . import __version__

        doc: dict[str, Any] = {"format": FORMAT, "pywapor": __version__}
        if self.name:
            doc["name"] = self.name
        doc["recipes"] = {}
        for name, made in self._recipes().items():
            if full or (made.custom and not made.params):
                doc["recipes"][name] = {"recipe": copy.deepcopy(dict(made.data))}
            elif made.params:
                doc["recipes"][name] = {"revision": made.revision, "params": dict(made.params)}
            else:
                doc["recipes"][name] = {"revision": made.revision}
        if self._removed:
            doc["removed"] = list(self._removed)
        if path is not None:
            with open(path, "w", encoding="utf8") as handle:
                json.dump(doc, handle, indent=1, ensure_ascii=False)
                handle.write("\n")
        return doc

    # -- what is in it -----------------------------------------------------------

    @property
    def recipes(self) -> dict[str, int | str]:
        """``{recipe: revision}``, those read first; ``"1+custom.<hash>"`` for a custom one."""
        return {name: made.revision if made.custom is None
                else f"{made.revision}+custom.{made.custom[:8]}"
                for name, made in self._recipes().items()}

    @property
    def layers(self) -> dict[str, str]:
        """``{layer: recipe}``: what the recipes make, and so what can be opened."""
        return {layer: name for name, made in self._recipes().items() for layer in made.layers}

    def __repr__(self) -> str:
        made = self._recipes()
        lines = [f"Recipe set {self.name}" if self.name else "Recipe set"]
        width = max((len(r.label) for r in made.values()), default=0)
        for recipe in made.values():
            reads = ", ".join(f"{k}@{v}" for k, v in recipe.reads.items())
            lines.append(f"  {recipe.label:<{width}}  {', '.join(recipe.layers)}"
                         + (f"  (reads {reads})" if reads else ""))
        if not made:
            lines.append("  no recipes")
        if self._removed:
            lines.append("  left unbuilt: " + ", ".join(self._removed))
        return "\n".join(lines)

    # -- inside ------------------------------------------------------------------

    def _add(self, name: str, revision: int | None = None,
             params: Mapping[str, Any] | None = None, *, reads: bool = True) -> None:
        name = _recipe.known(name)
        if revision is not None:
            revision = int(revision)
            if revision not in _recipe.revisions(name):
                raise RecipeSetError(f"recipe {name} has no revision {revision}; it has "
                                f"{_recipe.revisions(name)}")
        at = _recipe.latest(name) if revision is None else revision
        if params:
            Recipe.load(name, at).with_params(params)        # refuses a name no model has
        self._entries[name] = _Entry(revision=revision, params=dict(params or {}))
        if reads:
            for read in _recipe.reads_of(name, at):
                if read not in self._entries:
                    self._add(read)

    def _apply(self, change):
        """Run ``change`` and check the set; the set as it was when either fails."""
        before = copy.deepcopy(self._entries), list(self._removed), self.name
        try:
            out = change()
            self.name = None
            self._check()
        except Exception:
            self._entries, self._removed, self.name = before
            raise
        return out

    def _check(self) -> None:
        self._recipes()
        for slot in self._removed:
            self._split(slot)

    def _pins(self) -> dict[str, int]:
        return {}

    def _has(self, recipe: str) -> str:
        """``recipe``, which has to be one of the set's."""
        if recipe in self._entries:
            return recipe
        raise RecipeSetError(f"no recipe {recipe!r} here; there are {sorted(self._entries)}"
                             + _recipe.made_by(recipe, self.layers))

    def _maker(self, layer: str) -> str:
        """The recipe of the set that makes ``layer``."""
        makers = self.layers
        if layer in makers:
            return makers[layer]
        if layer in self._entries:
            raise RecipeSetError(f"{layer} is a recipe, not a layer: its layers are "
                                 f"{list(self._recipes()[layer].layers)}")
        raise RecipeSetError(f"no layer {layer!r} here; there are {sorted(makers)}")

    def _split(self, slot: str) -> tuple[str, str, str]:
        parts = str(slot).split("/", 2)
        if len(parts) != 3:
            raise RecipeSetError(f"a slot is '<recipe>/<stage>/<label>', got {slot!r}")
        recipe, stage, label = parts
        made = self._recipes()
        if recipe not in made:
            raise RecipeSetError(f"slot {slot!r}: there is no recipe {recipe!r}; it has {sorted(made)}")
        names = [s["name"] for s in made[recipe].stages]
        if stage not in names:
            raise RecipeSetError(f"slot {slot!r}: {made[recipe].label} has no stage {stage!r}; it has {names}")
        return recipe, stage, label

    def _read_names(self, name: str) -> list[str]:
        """The recipes ``name`` reads, at any revision it could be at here."""
        entry = self._entries[name]
        if entry.data is not None:
            return list(entry.data.get("reads", {}))
        if entry.revision is not None:
            return list(_recipe.reads_of(name, entry.revision))
        return sorted({read for revision in _recipe.revisions(name)
                       for read in _recipe.reads_of(name, revision)})

    def _recipes(self) -> dict[str, Recipe]:
        """The recipes at their revisions, those read first."""
        fixed = self._revisions()
        made = {}
        for name in self._read_first():
            entry = self._entries[name]
            if entry.data is not None:
                made[name] = Recipe.from_data(entry.data)
            else:
                made[name] = Recipe.load(name, fixed[name]).with_params(entry.params)
        return made

    def _read_first(self) -> list[str]:
        """The recipes in the set's own order, each after the ones it reads."""
        order: list[str] = []

        def place(name: str, readers: tuple[str, ...] = ()) -> None:
            if name in order:
                return
            if name in readers:
                raise RecipeSetError(f"the recipes {[*readers, name]} read each other")
            for read in self._read_names(name):
                if read in self._entries:
                    place(read, (*readers, name))
            order.append(name)

        for name in self._entries:
            place(name)
        return order

    def _revisions(self) -> dict[str, int]:
        """Each recipe's revision: as asked, as the folder pins it, as its reader has it, or the latest."""
        asked = self._pins()
        fixed: dict[str, int] = {}
        why: dict[str, str] = {}
        for name, entry in self._entries.items():
            if entry.data is not None:
                fixed[name], why[name] = int(entry.data["revision"]), "the file"
            elif entry.revision is not None:
                fixed[name], why[name] = entry.revision, "asked for"
            elif name in asked:
                if asked[name] not in _recipe.revisions(name):
                    from . import __version__

                    raise RecipeSetError(
                        f"the project folder was made with {name}@{asked[name]}, which pywapor "
                        f"{__version__} does not have (it has {_recipe.revisions(name)}): "
                        f"install the pywapor that has it"
                    )
                fixed[name], why[name] = asked[name], "the project folder's"

        def reads(name: str) -> dict[str, int]:
            entry = self._entries[name]
            if entry.data is not None:
                return {k: int(v) for k, v in entry.data.get("reads", {}).items()}
            return _recipe.reads_of(name, fixed[name])

        # What a recipe at a known revision reads is at the revision it reads.
        queue = list(fixed)
        while queue:
            name = queue.pop()
            for read, at in reads(name).items():
                if read not in self._entries:
                    raise RecipeSetError(f"{name}@{fixed[name]} reads {read}, which the recipe set lacks: "
                                    f"add_recipe({read!r})")
                if read not in fixed:
                    fixed[read], why[read] = at, f"read by {name}@{fixed[name]}"
                    queue.append(read)
                elif fixed[read] != at:
                    raise RecipeSetError(
                        f"{name}@{fixed[name]} ({why[name]}) reads {read}@{at}, and {read} is at "
                        f"revision {fixed[read]} here ({why[read]}): a recipe set holds one revision "
                        f"a recipe. {name} has the revisions {_recipe.revisions(name)}"
                    )
        # The rest: the latest revision that reads what the set has.
        for name in self._read_first():
            if name in fixed:
                continue
            for revision in _recipe.live_revisions(name):
                wanted = _recipe.reads_of(name, revision)
                if all(fixed.get(read) == at for read, at in wanted.items()):
                    fixed[name] = revision
                    break
            else:
                have = {read: fixed.get(read) for revision in _recipe.live_revisions(name)
                        for read in _recipe.reads_of(name, revision)}
                raise RecipeSetError(
                    f"no revision of {name} reads what the recipe set has ({have}): give its "
                    f"revision, or the revisions of what it reads"
                )
        return fixed
