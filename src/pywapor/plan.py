"""Plans: what a project builds.

``project.load_recipes(...)`` makes a recipe set (:mod:`pywapor.recipe_set`)
into a plan: the same recipes over the project's box and period, in its
folder. So a plan has slots, and knows which are on disk::

    project.load_recipes("WaPOR-L3")
    project.plan                                     # printed: what is on disk and what a run builds
    project.plan.slots                               # every store of the plan, by name
    project.plan.remove_slot("L3-etlook/dekads/derived:stored")
"""

from __future__ import annotations

import copy
import functools
import json
import logging

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from . import collect, grids, pins, steps
from . import recipe as _recipe
from .recipe import Recipe
from .recipe_set import RecipeSet, RecipeSetError

log = logging.getLogger(__name__)

#: cubit's options a project may set: how a run goes, never what it makes.
#: Everything that moves a value is the recipe's to say.
RUN_OPTIONS = frozenset({
    "memory_limit_gb", "memory_guard", "progress", "threads", "compute_threads",
    "blas_threads", "retry", "strict", "wait", "order_poll_s", "order_timeout_h",
    "cds_max_active", "resume_batch", "swath_batch", "configure_runtime",
    "discovery", "reader",
})


class PlanError(RecipeSetError):
    """No plan yet, or a slot it does not have."""


@dataclass
class _Binding:
    recipes: dict[str, Recipe]
    #: ``{"<recipe>.<stage>": cubit.Plan}``, each after the ones it reads.
    plans: dict[str, Any]
    #: ``{recipe: [rule name, ...]}``: the rules that applied over this box.
    rules: dict[str, list[str]]


class Plan(RecipeSet):
    """The plan of a project, ``project.plan``: made by ``project.load_recipes``, not by hand.

    Everything a :class:`RecipeSet` is, over the project's box and period and in
    its folder: so it has slots, and knows which are on disk. Printed, it
    says what is there and what a run builds. Changing it (``add_recipe``,
    ``remove_recipe``, ``remove_slot``) changes what the project runs, and
    leaves the recipe set that was loaded as it was.
    """

    # No annotations: the API page would list them as parameters to give, and nobody makes one by hand.
    def __init__(self, recipes, project):
        super().__init__()
        self._entries = copy.deepcopy(recipes._entries)
        self._removed = list(recipes._removed)
        self._project = project
        self._bound: _Binding | None = None
        self._bound_for: str | None = None
        self._check()
        self.name = recipes.name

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

        collect._sources()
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

    def remove_slot(self, slot: str) -> list[str]:
        """Leave a slot unbuilt, and everything made from it; the slots that go.

        ``slot`` is one of :attr:`slots`. Nothing is deleted: a store that
        is on disk stays, and is read by what still needs it.
        """
        before = set(self.removed)
        super().remove_slot(slot)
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
            name = self._maker(layer)
            stage_id = f"{name}.{bound.recipes[name].layers[layer]['stage']}"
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
