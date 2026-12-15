"""Plans: which recipes are built.

A plan is a set of recipes, each at one revision::

    plan = pywapor.Plan.from_name("WaPOR-L3")
    plan = pywapor.Plan.from_recipes(["L3-T-D"])       # a layer's name is its recipe's
    plan = pywapor.Plan.from_json("my_plan.json")

    plan.add_recipe("L3-QUAL-NDVI-D")
    plan.remove_recipe("L3-AETI-D")                    # and every recipe that reads it
    plan.recipes                                       # {"L3-RSM-D": 1, ...}
    plan.layers                                        # {"L3-RSM-D": "L3-RSM-D", ...}

**Revisions.** A recipe named without a revision is at the revision of the
project folder it is loaded into, where that folder has used the recipe
before, and at its latest otherwise (:mod:`pywapor.pins`). A recipe reads
another at one revision, and a plan holds one revision a recipe: asking for
``L3-AETI-D`` at revision 1 has ``L3-RSM-D`` at the revision that one reads.

**Custom recipes.** ``params=`` changes model parameters, and a plan file
written with ``to_json(..., full=True)`` holds its recipes in full, to edit.
Either makes the recipe custom: labelled ``L3-AETI-D@1+custom.<hash>``, with
stores of its own. Removing a recipe or a slot does not: what is left has
the values it had.

A plan has no box or period, so one plan can be loaded into any number of
projects. Loaded into one (``project.load_plan(plan)``) it is ``project.plan``,
a :class:`ProjectPlan`.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import os

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from . import grids, pins, steps
from . import recipe as _recipe
from .recipe import Recipe

log = logging.getLogger(__name__)

FORMAT = 1

#: cubit's options a project may set: how a run goes, never what it makes.
#: Everything that moves a value is the recipe's to say.
RUN_OPTIONS = frozenset({
    "memory_limit_gb", "memory_guard", "progress", "threads", "compute_threads",
    "blas_threads", "retry", "strict", "wait", "order_poll_s", "order_timeout_h",
    "cds_max_active", "resume_batch", "swath_batch", "configure_runtime",
    "discovery", "reader",
})


class PlanError(ValueError):
    """A plan that does not hold together, or a name it does not have."""


@dataclass
class _Entry:
    """One recipe of a plan, as it was asked for."""

    #: None: the folder's revision, or the latest.
    revision: int | None = None
    params: dict = field(default_factory=dict)
    #: A recipe in full, from a plan file: released or custom, as its hash says.
    data: dict | None = None


class Plan:
    """A set of recipes; see the module's docstring."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._removed: list[str] = []
        #: The named plan this is, while nothing was changed.
        self.name: str | None = None

    # -- making one ------------------------------------------------------------

    @classmethod
    def from_name(cls, name: str) -> "Plan":
        """One of the named plans (:func:`pywapor.plans`); ``WaPOR-L3`` is the one of 4.0.0."""
        named = _recipe.index()["plans"]
        if name not in named:
            raise PlanError(f"no plan {name!r}; there are {sorted(named)}")
        plan = cls()
        for member in named[name]:
            plan._add(member)
        plan._check()
        plan.name = name
        return plan

    @classmethod
    def from_recipes(cls, names: Sequence[str] | str, *,
                     revisions: Mapping[str, int] | None = None,
                     params: Mapping[str, Mapping[str, Any]] | None = None) -> "Plan":
        """A plan of these recipes and what they read.

        ``names`` are recipes or layers. ``revisions`` is ``{name: revision}``
        and ``params`` ``{name: {parameter: value}}``, for any recipe of the
        plan, those read included.
        """
        if isinstance(names, str):
            names = [names]
        revisions = {_recipe.resolve(k): int(v) for k, v in (revisions or {}).items()}
        params = {_recipe.resolve(k): dict(v) for k, v in (params or {}).items()}
        plan = cls()
        for name in names:
            name = _recipe.resolve(name)
            plan._add(name, revisions.get(name), params.get(name))
        for name in {*revisions, *params}:
            if name not in plan._entries:
                raise PlanError(
                    f"revisions/params name {name}, which is not in the plan: it has "
                    f"{sorted(plan._entries)}"
                )
            plan._add(name, revisions.get(name), params.get(name))
        plan._check()
        return plan

    @classmethod
    def from_json(cls, source: str | os.PathLike | Mapping) -> "Plan":
        """A plan from a file :meth:`to_json` wrote, edited or not."""
        if isinstance(source, Mapping):
            doc = source
        else:
            with open(source, encoding="utf8") as handle:
                doc = json.load(handle)
        if doc.get("format") != FORMAT or "recipes" not in doc:
            raise PlanError(
                f"not a plan file of format {FORMAT}: format {doc.get('format')!r}, "
                f"keys {sorted(doc)}"
            )
        plan = cls()
        for name, spec in doc["recipes"].items():
            if "recipe" in spec:
                data = copy.deepcopy(dict(spec["recipe"]))
                if data.get("recipe") != name:
                    raise PlanError(f"the plan file has recipe {data.get('recipe')!r} under {name!r}")
                Recipe.from_data(data)                       # refuses what is not a recipe
                plan._entries[name] = _Entry(data=data)
            else:
                revision = spec.get("revision")
                plan._add(name, None if revision is None else int(revision), spec.get("params"),
                          reads=False)
        plan._removed = [str(slot) for slot in doc.get("removed", ())]
        plan._check()
        plan.name = doc.get("name")
        return plan

    # -- changing it -----------------------------------------------------------

    def add_recipe(self, name: str, revision: int | None = None,
                   params: Mapping[str, Any] | None = None) -> "Plan":
        """Add a recipe, by its name or a layer's, and the recipes it reads.

        Again for a recipe the plan has: its revision and parameters are set
        anew. ``params`` change model parameters and make the recipe custom.
        """
        self._apply(lambda: self._add(name, revision, params))
        return self

    def remove_recipe(self, name: str) -> list[str]:
        """Remove a recipe and every recipe that reads it; the names removed."""
        def remove() -> list[str]:
            target = self._name_in_plan(name)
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

    def remove(self, slot: str) -> list[str]:
        """Leave a slot unbuilt, and everything made from it.

        ``slot`` is ``<recipe>/<stage>/<label>``, as :attr:`ProjectPlan.slots`
        lists them: ``"L3-AETI-D/dekads/derived:stored"``. On a plan that is
        not loaded into a project the name is kept and checked at loading.
        """
        def remove() -> list[str]:
            self._split(slot)
            if slot not in self._removed:
                self._removed.append(slot)
            return [slot]

        return self._apply(remove)

    def to_json(self, path: str | os.PathLike | None = None, *, full: bool = False) -> dict:
        """The plan as JSON, written to ``path`` when one is given.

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
        """``{layer: recipe}``: what the plan makes, and so what can be opened."""
        return {layer: name for name, made in self._recipes().items() for layer in made.layers}

    def __repr__(self) -> str:
        made = self._recipes()
        lines = [f"Plan {self.name}" if self.name else "Plan"]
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
        name = _recipe.resolve(name)
        if revision is not None:
            revision = int(revision)
            if revision not in _recipe.revisions(name):
                raise PlanError(f"recipe {name} has no revision {revision}; it has "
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
        """Run ``change`` and check the plan; the plan as it was when either fails."""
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

    def _name_in_plan(self, name: str) -> str:
        if name in self._entries:
            return name
        for recipe, made in self._recipes().items():
            if name in made.layers:
                return recipe
        raise PlanError(f"the plan has no recipe or layer {name!r}; it has the recipes "
                        f"{sorted(self._entries)} and the layers {sorted(self.layers)}")

    def _split(self, slot: str) -> tuple[str, str, str]:
        parts = str(slot).split("/", 2)
        if len(parts) != 3:
            raise PlanError(f"a slot is '<recipe>/<stage>/<label>', got {slot!r}")
        recipe, stage, label = parts
        made = self._recipes()
        if recipe not in made:
            raise PlanError(f"slot {slot!r}: the plan has no recipe {recipe!r}; it has {sorted(made)}")
        names = [s["name"] for s in made[recipe].stages]
        if stage not in names:
            raise PlanError(f"slot {slot!r}: {made[recipe].label} has no stage {stage!r}; it has {names}")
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
        """The plan's recipes at their revisions, those read first."""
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
        """The plan's recipes in its own order, each after the ones it reads."""
        order: list[str] = []

        def place(name: str, readers: tuple[str, ...] = ()) -> None:
            if name in order:
                return
            if name in readers:
                raise PlanError(f"the recipes {[*readers, name]} read each other")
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
                fixed[name], why[name] = int(entry.data["revision"]), "the plan file"
            elif entry.revision is not None:
                fixed[name], why[name] = entry.revision, "asked for"
            elif name in asked:
                if asked[name] not in _recipe.revisions(name):
                    from . import __version__

                    raise PlanError(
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
                    raise PlanError(f"{name}@{fixed[name]} reads {read}, which the plan lacks: "
                                    f"plan.add_recipe({read!r})")
                if read not in fixed:
                    fixed[read], why[read] = at, f"read by {name}@{fixed[name]}"
                    queue.append(read)
                elif fixed[read] != at:
                    raise PlanError(
                        f"{name}@{fixed[name]} ({why[name]}) reads {read}@{at}, and {read} is at "
                        f"revision {fixed[read]} here ({why[read]}): a plan holds one revision "
                        f"a recipe. {name} has the revisions {_recipe.revisions(name)}"
                    )
        # The rest: the latest revision that reads what the plan has.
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
                raise PlanError(
                    f"no revision of {name} reads what the plan has ({have}): give its "
                    f"revision, or the revisions of what it reads"
                )
        return fixed


# -- a plan in a project -------------------------------------------------------

@dataclass
class _Binding:
    recipes: dict[str, Recipe]
    #: ``{"<recipe>.<stage>": cubit.Plan}``, each after the ones it reads.
    plans: dict[str, Any]
    #: ``{recipe: [rule name, ...]}``: the rules that applied over this box.
    rules: dict[str, list[str]]


class ProjectPlan(Plan):
    """The plan of a project, ``project.plan``: made by ``project.load_plan``, not by hand.

    Everything a :class:`Plan` is, over the project's box and period and in
    its folder: so it has slots, and knows which are on disk. Printed, it
    says what is there and what a run builds. Changing it (``add_recipe``,
    ``remove_recipe``, ``remove``) changes what the project runs, and leaves
    the plan that was loaded as it was.
    """

    # No annotations: the API page would list them as parameters to give, and nobody makes one by hand.
    def __init__(self, plan, project):
        super().__init__()
        self._entries = copy.deepcopy(plan._entries)
        self._removed = list(plan._removed)
        self._project = project
        self._bound: _Binding | None = None
        self._bound_for: str | None = None
        self._check()
        self.name = plan.name

    # -- binding -----------------------------------------------------------------

    def _pins(self) -> dict[str, int]:
        return pins.pinned(self._project.folder)

    def _asked(self) -> str:
        """The recipes as asked for, as text: what the binding was made for."""
        return json.dumps({name: [entry.revision, entry.params,
                                  None if entry.data is None else _recipe.content_hash(entry.data)]
                           for name, entry in self._entries.items()}, sort_keys=True, default=str)

    def _check(self) -> None:
        # The cubit plans are made again only when the recipes changed: a slot
        # removed leaves them as they are, and a live view goes on following them.
        asked = self._asked()
        bound = self._bound if self._bound is not None and asked == self._bound_for else self._bind()
        for slot in self._removed:
            self._pair(slot, bound)
        self._bound, self._bound_for = bound, asked

    def _rebind(self) -> None:
        """Bind anew: the folder's pins moved."""
        self._bound = None
        self._check()

    def _bind(self) -> _Binding:
        import cubit

        project = self._project
        made = self._recipes()
        plans: dict[str, Any] = {}
        slots: dict[tuple[str, str, str], Any] = {}
        rules: dict[str, list[str]] = {}
        for name, recipe in made.items():
            data, rules[name] = recipe.bound_to(project.bb)
            extent, grid_options = grids.bind(data["grid"], project.bb)
            registry = cubit.Registry.load(source=data["registry"]["variables"],
                                           info=data["registry"]["variable_info"])
            configs = {stage["name"]: stage["config"] for stage in data["stages"]}
            for stage in data["stages"]:
                period = project.period
                reach = stage.get("period")
                if reach:
                    # A later stage's smoother reads this one's slot from before and
                    # after the period: this stage is made over what it reads.
                    period = cubit.upstream_period(
                        configs[reach["upstream_of"]], project.period, upstream=reach.get("slot"))
                upstream = [slots[(u.get("recipe", name), u["stage"], u["slot"])]
                            for u in stage.get("upstream", ())]
                read_from = {label: plans[f"{w.get('recipe', name)}.{w['stage']}"]
                             for label, w in stage.get("read_from", {}).items()}
                stage_id = f"{name}.{stage['name']}"
                plan = cubit.plan(
                    copy.deepcopy(stage["config"]), extent=extent, period=period,
                    workdir=project.folder, registry=registry, name=stage_id,
                    options={**grid_options, **project.options},
                    upstream=upstream or None, read_from=read_from or None,
                    quality=stage.get("quality", False),
                )
                for slot in stage.get("derive", ()):
                    slots[(name, stage["name"], slot["name"])] = plan.derive(
                        slot["name"], functools.partial(steps.run, slot["steps"]),
                        # Ours, not cubit's reading of the function: the recipe and
                        # revision, the steps with their arguments and versions.
                        key=f"pywapor {recipe.label} | {steps.key(slot['steps'])}",
                        variables=slot["variables"], static=slot.get("static", False),
                        quality_of=slot.get("quality_of"), partial=slot.get("partial", False),
                        describe=f"{recipe.label}: " + " > ".join(
                            s["step"] if s["step"] != "model" else f"model {s['model']}"
                            for s in slot["steps"]),
                    )
                plans[stage_id] = plan
        pins.pin(project.folder, {name: recipe.revision for name, recipe in made.items()},
                 custom={recipe.label: dict(recipe.data) for recipe in made.values() if recipe.custom})
        return _Binding(recipes=made, plans=plans, rules=rules)

    def _binding(self) -> _Binding:
        if self._bound is None:
            self._check()
        return self._bound

    @property
    def _cubit(self) -> dict[str, Any]:
        """The cubit plans underneath, ``{"<recipe>.<stage>": cubit.Plan}``, each after those it reads."""
        return dict(self._binding().plans)

    @property
    def rules(self) -> dict[str, list[str]]:
        """``{recipe: [rule, ...]}``: the choices its recipes made for this box."""
        return {name: list(applied) for name, applied in self._binding().rules.items() if applied}

    # -- slots -------------------------------------------------------------------

    @staticmethod
    def _slot_id(stage_id: str, label: str) -> str:
        recipe, stage = stage_id.rsplit(".", 1)
        return f"{recipe}/{stage}/{label}"

    def _own(self, stage_id: str, bound: _Binding | None = None) -> list[str]:
        """The labels of a stage's own slots: not another stage's, read here."""
        plan = (bound or self._binding()).plans[stage_id]
        return [label for label in plan.order if plan.stages[label].owner is None]

    def _pair(self, slot: str, bound: _Binding | None = None) -> tuple[str, str]:
        recipe, stage, label = self._split(slot)
        stage_id = f"{recipe}.{stage}"
        own = self._own(stage_id, bound)
        if label not in own:
            raise PlanError(f"slot {slot!r}: stage {recipe}/{stage} has no slot {label!r}; it has {own}")
        return stage_id, label

    def _listed(self, stage_id: str) -> list[str]:
        """A stage's own slots less its axes, which are how a slot is made and hold nothing."""
        plan = self._binding().plans[stage_id]
        return [label for label in self._own(stage_id) if plan.stages[label].kind != "axis"]

    @property
    def slots(self) -> list[str]:
        """Every slot, ``<recipe>/<stage>/<label>``, in the order they are built.

        ``raw:`` is a source as downloaded, ``aligned:`` a variable on the
        recipe's grid and time steps, ``cube`` those together and
        ``derived:`` what a model or a step made of the cube.
        """
        return [self._slot_id(stage_id, label)
                for stage_id in self._binding().plans for label in self._listed(stage_id)]

    def _downstream(self, start: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
        """``start`` and every ``(stage, label)`` made from them, across the stages."""
        plans = self._binding().plans
        stage_of = {id(plan): stage_id for stage_id, plan in plans.items()}
        made_from: dict[tuple[str, str], set] = defaultdict(set)
        for stage_id, plan in plans.items():
            for label, stage in plan.stages.items():
                for dep in stage.deps:
                    made_from[(stage_id, dep)].add((stage_id, label))
                if stage.owner is not None and stage.owner_label and id(stage.owner) in stage_of:
                    made_from[(stage_of[id(stage.owner)], stage.owner_label)].add((stage_id, label))
        seen = set(start)
        stack = list(seen)
        while stack:
            for child in made_from[stack.pop()]:
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return seen

    def _gone(self) -> set[tuple[str, str]]:
        return self._downstream(self._pair(slot) for slot in self._removed) if self._removed else set()

    @property
    def removed(self) -> list[str]:
        """The slots left unbuilt: those removed and everything made from them."""
        gone = self._gone()
        return [self._slot_id(stage_id, label) for stage_id in self._binding().plans
                for label in self._listed(stage_id) if (stage_id, label) in gone]

    def remove(self, slot: str) -> list[str]:
        """Leave a slot unbuilt, and everything made from it; the slots that go.

        ``slot`` is one of :attr:`slots`. Nothing is deleted: a store that
        is on disk stays, and is read by what still needs it.
        """
        before = set(self.removed)
        super().remove(slot)
        return [s for s in self.removed if s not in before]

    # -- running -----------------------------------------------------------------

    def _reads(self, stage_id: str, *, whole: bool = False) -> set[str]:
        """The stages ``stage_id`` reads, and theirs; ``whole``: by a derived slot only.

        A stage read by a derived slot is run whole by cubit when its reader
        is; one read by a raw store alone (``read_from``) writes that store.
        """
        plans = self._binding().plans
        stage_of = {id(plan): sid for sid, plan in plans.items()}
        found: set[str] = set()
        stack = [stage_id]
        while stack:
            for stage in plans[stack.pop()].stages.values():
                read = stage_of.get(id(stage.owner)) if stage.owner is not None else None
                if read is None or read in found or (whole and stage.kind != "derived"):
                    continue
                found.add(read)
                stack.append(read)
        return found

    def _stages_of(self, layers: Sequence[str]) -> list[str]:
        """The stages a run of ``layers`` ends at; every stage for none."""
        bound = self._binding()
        if not layers:
            return list(bound.plans)
        wanted = []
        for layer in layers:
            name = self._name_in_plan(layer)
            made = bound.recipes[name]
            places = [made.layers[layer]] if layer in made.layers else list(made.layers.values())
            for place in places:
                stage_id = f"{name}.{place['stage']}"
                if stage_id not in wanted:
                    wanted.append(stage_id)
        return wanted

    def _kinds(self, stage_id: str) -> tuple[str, ...]:
        """The kinds of slot a run writes in a stage, where its recipe says: none is every slot.

        A quality layer is read off the raw stores, and its recipe leaves
        the passes on the grid unwritten (``"write"`` in the stage). Only
        for a stage a run ends at: one read by another is run whole.
        """
        name, stage = stage_id.rsplit(".", 1)
        plan = self._binding().plans[stage_id]
        there = {s.kind for s in plan.stages.values()}
        return tuple(kind for kind in self._binding().recipes[name].stage(stage).get("write", ())
                     if kind in there)

    def _run(self, *layers: str) -> dict[str, Any]:
        """Build what the plan asks for; ``{"<recipe>.<stage>": result}``.

        Every stage, or with ``layers`` those the layers are in and what
        they read. For :meth:`pywapor.Project.run`.
        """
        plans = self._binding().plans
        wanted = self._stages_of(layers)
        results: dict[str, Any] = {}
        if not self._removed:
            # cubit runs a chain from its end: the stage asked for has the stages
            # it reads build all of theirs first, and places every order of the
            # chain (the Climate Data Store's) before anything is built.
            ends = [s for s in wanted
                    if not any(s in self._reads(other, whole=True) for other in wanted if other != s)]
            ends.sort(key=lambda s: -len(self._reads(s)))
            for stage_id in ends:
                results[stage_id] = plans[stage_id].materialize(*self._kinds(stage_id), wait=False)
            for stage_id in ends:
                if results[stage_id].pending:
                    results[stage_id] = plans[stage_id].materialize(*self._kinds(stage_id))
            return results

        # With slots removed each stage is told what to write, in order, and a
        # slot whose input was not made is left with it.
        gone = self._gone()
        needed = set(wanted).union(*(self._reads(s) for s in wanted))
        for stage_id in (s for s in plans if s in needed):
            plan = plans[stage_id]
            for label, stage in plan.stages.items():
                if stage.owner is not None and stage.cacheable and not plan.is_cached(label):
                    gone |= self._downstream([(stage_id, label)])
            kinds = self._kinds(stage_id)
            labels = [
                label for label in self._own(stage_id)
                if (stage_id, label) not in gone
                and plan.stages[label].kind != "cube" and plan.enabled(label)
                and (not kinds or plan.stages[label].kind in kinds)
                and not (plan.stages[label].serves and plan.is_cached(plan.stages[label].serves)
                         and not plan.is_cached(label))
            ]
            if labels:
                results[stage_id] = plan.materialize(*labels, upstream=False)
        return results

    def _credentials(self) -> dict[str, dict]:
        """The logins a run would read with: ``{provider: {"slots", "resolved", ...}}``.

        Only those of the stores that are not on disk yet.
        """
        out: dict[str, dict] = {}
        for stage_id, plan in self._binding().plans.items():
            for provider, status in plan.credentials(upstream=False).items():
                entry = out.setdefault(provider, {**status, "slots": []})
                entry["slots"] += [self._slot_id(stage_id, s) for s in status["slots"]
                                   if " (" not in s]
        return out

    # -- reporting ---------------------------------------------------------------

    def status(self) -> dict[str, str]:
        """``{slot: state}``: ``built``, ``to build``, ``removed`` or ``not stored``."""
        gone = self._gone()
        out = {}
        for stage_id, plan in self._binding().plans.items():
            for label in self._listed(stage_id):
                slot = self._slot_id(stage_id, label)
                if (stage_id, label) in gone:
                    out[slot] = "removed"
                elif (not plan.enabled(label) or plan.stages[label].kind == "cube"
                      or (self._kinds(stage_id) and plan.stages[label].kind not in self._kinds(stage_id))):
                    out[slot] = "not stored"
                else:
                    out[slot] = "built" if plan.is_cached(label) else "to build"
        return out

    def __repr__(self) -> str:
        bound = self._binding()
        project = self._project
        status = self.status()
        lines = [
            (f"Plan {self.name}" if self.name else "Plan")
            + f" in {project.folder}",
            f"  box {list(project.bb)}, {project.period[0]} to {project.period[1]}",
        ]
        width = max((len(r.label) for r in bound.recipes.values()), default=0)
        for name, recipe in bound.recipes.items():
            mine = [state for slot, state in status.items() if slot.startswith(name + "/")]
            built, todo = mine.count("built"), mine.count("to build")
            removed = mine.count("removed")
            lines.append(
                f"  {recipe.label:<{width}}  {', '.join(recipe.layers)}: "
                f"{built} of {built + todo} stores built"
                + (f", {removed} slots removed" if removed else "")
            )
            for rule in bound.rules.get(name, ()):
                lines.append(f"  {'':<{width}}  here: {rule}")
        if not bound.recipes:
            lines.append("  no recipes")
        return "\n".join(lines)
