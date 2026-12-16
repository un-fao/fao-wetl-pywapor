"""Recipes: how layers are made, as data.

A recipe says how one or more layers are made: which sources, aligned how,
through which model with which parameters, stored how. It ships as JSON, one
file a **revision** (``recipes/<NAME>/<N>.json``), and a released revision is
never edited: ``recipes/index.json`` holds its sha256 and
:func:`check_index` fails when the file no longer matches. An improvement is
a new revision, and the old one stays loadable, so data made with it can be
made again -- by today's code, with every fix since.

**Names.** A recipe is ``<level>-<model>``: ``L3-etlook`` runs
``pywapor.models.etlook`` at level 3. Where one model serves several layers
that have nothing to do with each other, what it is used for comes first,
with an underscore (``L3-ndvi_quality``). A *variant*, the same model at the same level
on other data or another grid, adds a third part, and adds it to its layers
too: a recipe ``L3-etlook-10m`` would make ``L3-E-D-10m``. So a WaPOR code
alone is always the layer made as WaPOR makes it, and no two recipes make the
same layer. :func:`check_index` holds the shipped recipes to this. None of
4.0.0 is a variant.

A recipe that runs no model is named after what it reads:
``WaPOR3-L3-D-reference`` downloads the dekadal layers of WaPOR 3 as FAO publishes them,
to compare with. Its variant is ``reference``, so its layers are ``L3-T-D-reference`` and so on.

What is in a revision (``format`` 1):

``model``, ``variant``
    The model, by its name in :mod:`pywapor.models` (null for a recipe that
    runs none), and the variant where the recipe is one.

``stages``
    What is built, in order. Each stage has a ``config`` (its variables,
    their sources and how they are put on one grid and time axis), the
    derived slots made from that (``derive``, as lists of
    :mod:`pywapor.steps`), the slots of earlier stages it reads
    (``upstream``, ``read_from``) and, where a later stage's smoother reads
    further than the period, how much further (``period``).
``registry``
    The definitions of the sources and variables the configs name, copied in
    when the revision was frozen, so a default that changes in a later
    version does not move this revision.
``grid``
    How a bounding box becomes an extent and a CRS (:mod:`pywapor.grids`).
``rules``
    Choices that depend on where the box is: a source that only covers part
    of the world, and its stand-in elsewhere.
``reads``
    ``{recipe: revision}`` of the recipes whose slots it takes.
``layers``
    ``{layer: {stage, slot, variable[, daily]}}``: where each layer is, and
    its daily series where there is one.

A recipe with parameters changed (``RecipeSet.from_recipes(..., params=...)``) or
loaded from an edited file is **custom**: its label ends in ``+custom.<hash>``
and its derived slots are keyed by that hash, so its stores are its own.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json

from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Mapping

FORMAT = 1


class RecipeError(ValueError):
    """A recipe or revision that does not exist, or is not what it says."""


# -- the files -----------------------------------------------------------------

def _root():
    return resources.files("pywapor") / "recipes"


@functools.lru_cache(maxsize=None)
def index() -> dict:
    """``recipes/index.json``: the recipes with their revisions, and the recipe sets."""
    return json.loads((_root() / "index.json").read_text(encoding="utf8"))


@functools.lru_cache(maxsize=None)
def _text(name: str, revision: int) -> str:
    path = _root() / name / f"{revision}.json"
    if not path.is_file():
        raise RecipeError(f"recipe {name!r} has no revision {revision}")
    return path.read_text(encoding="utf8")


def released(name: str, revision: int) -> dict:
    """A released revision's JSON, as a new dict."""
    return json.loads(_text(name, int(revision)))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def content_hash(data: Mapping) -> str:
    """A hash of what a recipe computes: its JSON with the comments left out.

    ``comment`` keys say why, not what, and ``revision`` is a number: neither
    changes a value, so neither is in the hash.
    """
    def strip(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: strip(v) for k, v in value.items() if k != "comment"}
        if isinstance(value, (list, tuple)):
            return [strip(v) for v in value]
        return value

    body = {k: v for k, v in strip(data).items() if k not in ("revision", "title")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf8")).hexdigest()


# -- names ---------------------------------------------------------------------

def names() -> list[str]:
    return sorted(index()["recipes"])


def revisions(name: str) -> list[int]:
    entry = index()["recipes"].get(name)
    if entry is None:
        raise RecipeError(f"no recipe {name!r}; there are {names()}")
    return sorted(int(r) for r in entry["revisions"])


def live_revisions(name: str) -> list[int]:
    """The revisions of ``name`` that are not retired, latest first."""
    entry = index()["recipes"][name]["revisions"]
    return sorted((int(r) for r, info in entry.items() if not info.get("retired")), reverse=True)


def latest(name: str) -> int:
    """The latest revision of ``name`` that is not retired."""
    live = live_revisions(name)
    if not live:
        raise RecipeError(f"every revision of recipe {name!r} is retired")
    return live[0]


def reads_of(name: str, revision: int) -> dict[str, int]:
    """``{recipe: revision}`` a released revision reads."""
    return {k: int(v) for k, v in released(name, revision).get("reads", {}).items()}


def maker(layer: str) -> str:
    """The recipe that makes ``layer``."""
    for name, entry in index()["recipes"].items():
        if layer in entry["layers"]:
            return name
    layers = sorted({made for entry in index()["recipes"].values() for made in entry["layers"]})
    raise RecipeError(f"no layer {layer!r}; there are {layers}")


def known(name: str) -> str:
    """``name``, which has to be a recipe's."""
    recipes = index()["recipes"]
    if name in recipes:
        return name
    makers = {layer: r for r, entry in recipes.items() for layer in entry["layers"]}
    raise RecipeError(f"no recipe {name!r}; there are {names()}" + made_by(name, makers))


def made_by(name: str, makers: Mapping[str, str]) -> str:
    """For the message on a layer given where a recipe is taken: the recipe that makes it."""
    return f". {name} is a layer, made by {makers[name]}" if name in makers else ""


# -- a recipe ------------------------------------------------------------------

@dataclass(frozen=True)
class Recipe:
    """One recipe at one revision, released or custom."""

    data: Mapping
    #: The hash of a custom recipe, None for a released revision as it ships.
    custom: str | None = None
    #: The parameters :meth:`with_params` changed, for a recipe set's JSON; empty
    #: for a released revision and for a recipe read from an edited file.
    params: Mapping = field(default_factory=dict, compare=False)

    @property
    def name(self) -> str:
        return self.data["recipe"]

    @property
    def revision(self) -> int:
        return int(self.data["revision"])

    @property
    def label(self) -> str:
        """``L3-etlook@1``, or ``L3-etlook@1+custom.1a2b3c4d``."""
        base = f"{self.name}@{self.revision}"
        return base if self.custom is None else f"{base}+custom.{self.custom[:8]}"

    @property
    def level(self) -> int:
        return int(self.data["level"])

    @property
    def model(self) -> str | None:
        """The model it runs, by its name in :mod:`pywapor.models`; None for a recipe that only reads."""
        return self.data["model"]

    @property
    def layers(self) -> dict[str, dict]:
        return dict(self.data["layers"])

    @property
    def reads(self) -> dict[str, int]:
        return {k: int(v) for k, v in self.data.get("reads", {}).items()}

    @property
    def stages(self) -> list[dict]:
        return list(self.data["stages"])

    def stage(self, name: str) -> dict:
        for stage in self.data["stages"]:
            if stage["name"] == name:
                return stage
        raise RecipeError(f"{self.label} has no stage {name!r}")

    def __repr__(self) -> str:
        return f"Recipe({self.label}: {', '.join(self.layers)})"

    # -- loading ---------------------------------------------------------------

    @classmethod
    def load(cls, name: str, revision: int | None = None) -> "Recipe":
        """A released revision of ``name``; the latest when none is given."""
        name = known(name)
        revision = latest(name) if revision is None else int(revision)
        info = index()["recipes"][name]["revisions"].get(str(revision))
        if info is None:
            raise RecipeError(
                f"recipe {name!r} has no revision {revision}; it has {revisions(name)}"
            )
        if info.get("retired"):
            # Still loadable: stores made with it stay readable. Running it is
            # what fails, at the source that is gone, and this says why first.
            import logging

            logging.getLogger(__name__).warning(
                "%s@%s is retired: %s", name, revision, info["retired"])
        return cls(_check(released(name, revision)))

    @classmethod
    def from_data(cls, data: Mapping) -> "Recipe":
        """A recipe from its JSON: released when it is a revision as shipped, custom otherwise."""
        data = _check(copy.deepcopy(dict(data)))
        name, revision = data["recipe"], int(data["revision"])
        try:
            shipped = released(name, revision)
        except RecipeError:
            shipped = None
        digest = content_hash(data)
        if shipped is not None and content_hash(shipped) == digest:
            return cls(data)
        return cls(data, custom=digest)

    # -- changing --------------------------------------------------------------

    def with_params(self, params: Mapping[str, Any]) -> "Recipe":
        """This recipe with model parameters changed: a custom recipe.

        Each name is set in every ``model`` step that has it (the soil
        moisture and the ETLook steps share ``..._at_full_vegetation``); a
        name no step has is refused with the ones there are.
        """
        if not params:
            return self
        data = copy.deepcopy(dict(self.data))
        known: set[str] = set()
        hit: set[str] = set()
        for stage in data["stages"]:
            for slot in stage.get("derive", ()):
                for step in slot["steps"]:
                    if step["step"] != "model":
                        continue
                    known |= set(step.get("params", {}))
                    for key, value in params.items():
                        if key in step.get("params", {}):
                            step["params"][key] = value
                            hit.add(key)
        missing = sorted(set(params) - hit)
        if missing:
            raise RecipeError(
                f"{self.label} has no parameter(s) {missing}; its models take "
                f"{sorted(known)}"
            )
        made = Recipe.from_data(data)
        return Recipe(made.data, made.custom, {**self.params, **params})

    def bound_to(self, bb) -> tuple[dict, list[str]]:
        """This recipe's JSON over the box ``bb``, and the names of the rules that applied.

        A rule is a choice that depends on where the box is: a source that
        covers part of the world only, and what stands in for it elsewhere.
        ``unless_inside`` lists boxes; the rule applies when ``bb`` is not
        wholly inside one of them (``inside``: when it is). What it does is
        ``set``: a value at a path in a stage's config.
        """
        from .grids import inside

        data = copy.deepcopy(dict(self.data))
        applied = []
        for rule in data.get("rules", ()):
            within = lambda boxes: any(inside(bb, box) for box in boxes)
            if "unless_inside" in rule and within(rule["unless_inside"]):
                continue
            if "inside" in rule and not within(rule["inside"]):
                continue
            for change in rule["set"]:
                target = next(s for s in data["stages"] if s["name"] == change["stage"])["config"]
                *path, last = change["path"]
                for key in path:
                    target = target[key]
                target[last] = copy.deepcopy(change["value"])
            applied.append(rule["name"])
        return data, applied


def _check(data: dict) -> dict:
    if data.get("format") != FORMAT:
        raise RecipeError(
            f"recipe format {data.get('format')!r}: this pywapor reads format {FORMAT}"
        )
    missing = {"recipe", "revision", "level", "model", "grid", "stages", "layers", "registry"} - set(data)
    if missing:
        raise RecipeError(f"recipe {data.get('recipe')!r} lacks {sorted(missing)}")
    stages = [s["name"] for s in data["stages"]]
    for rule in data.get("rules", ()):
        if not ({"unless_inside", "inside"} & set(rule)) or "set" not in rule or "name" not in rule:
            raise RecipeError(f"{data['recipe']}: a rule needs a name, 'inside' or 'unless_inside', and 'set'")
        for change in rule["set"]:
            if change["stage"] not in stages:
                raise RecipeError(f"{data['recipe']}: rule {rule['name']!r} sets stage "
                                  f"{change['stage']!r}, which is not one of {stages}")
    for layer, where in data["layers"].items():
        for place in (where, where.get("daily")):
            if place is not None and place["stage"] not in stages:
                raise RecipeError(
                    f"{data['recipe']}: layer {layer} is in stage "
                    f"{place['stage']!r}, which is not one of {stages}"
                )
    return data


def _name_problems(data: Mapping) -> list[str]:
    """What of a recipe's name does not say its level, model and variant; see the module's docstring."""
    name, model, variant = data["recipe"], data["model"], data.get("variant")
    level, _, rest = name.partition("-")
    subject, _, last = rest.partition("-")
    problems = []
    if model is None:
        # Named after what it reads; its variant keeps its layers apart from those that are made.
        if not variant or not name.endswith(f"-{variant}"):
            problems.append(f"{name}: a recipe that runs no model ends in its variant ({variant})")
        if any(step["step"] == "model" for stage in data["stages"]
               for slot in stage.get("derive", ()) for step in slot["steps"]):
            problems.append(f"{name}: says it runs no model, and a step does")
    elif level != f"L{data['level']}" or (last or None) != variant \
            or not (subject == model or subject.endswith(f"_{model}")):
        problems.append(f"{name}: a recipe of level {data['level']} that runs {model}"
                        + (f", variant {variant}," if variant else "")
                        + f" is named L{data['level']}-{model}" + (f"-{variant}" if variant else ""))
    if model is not None and not any(step["step"] == "model" and step["model"] == model for stage in data["stages"]
               for slot in stage.get("derive", ()) for step in slot["steps"]):
        problems.append(f"{name}: no step runs its model {model}")
    if variant:
        problems += [f"{name}: its layer {layer} has to end in -{variant}"
                     for layer in data["layers"] if not layer.endswith(f"-{variant}")]
    return problems


def check_index() -> list[str]:
    """What of the shipped recipes does not match ``index.json``; empty when all does."""
    problems = []
    for name, entry in index()["recipes"].items():
        for revision, info in entry["revisions"].items():
            try:
                text = _text(name, int(revision))
            except RecipeError as exc:
                problems.append(str(exc))
                continue
            if sha256_text(text) != info["sha256"]:
                problems.append(
                    f"{name}@{revision} was edited after its release: its "
                    f"sha256 is no longer the index's. A change is a new revision."
                )
            data = json.loads(text)
            if sorted(data["layers"]) != sorted(entry["layers"]):
                problems.append(f"{name}@{revision}: its layers are not the index's")
            problems += _name_problems(data)
            for read, at in data.get("reads", {}).items():
                if str(at) not in index()["recipes"].get(read, {}).get("revisions", {}):
                    problems.append(f"{name}@{revision} reads {read}@{at}, which does not exist")
    makers: dict[str, list[str]] = {}
    for name, entry in index()["recipes"].items():
        for layer in entry["layers"]:
            makers.setdefault(layer, []).append(name)
    problems += [f"layer {layer} is made by {both}: a variant names its layers after itself"
                 for layer, both in makers.items() if len(both) > 1]
    for name, entry in index()["recipes"].items():
        # A recipe's values move when those of what it reads do, so a new
        # revision there is a new revision here: the latest reads the latest.
        for read, at in reads_of(name, latest(name)).items():
            if at != latest(read):
                problems.append(f"{name}@{latest(name)} reads {read}@{at}, and {read}'s latest is "
                                f"{latest(read)}: {name} needs a revision that reads it")
    for name, members in index().get("recipe_sets", {}).items():
        for member in members:
            if member not in index()["recipes"]:
                problems.append(f"recipe set {name} lists {member}, which is not a recipe")
    return problems
