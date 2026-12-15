"""A project: a folder, a bounding box and a period, and the plan loaded into it::

    project = pywapor.Project("/data/mwea", [37.25, -0.81, 37.46, -0.60],
                              ["2025-01-01", "2025-03-31"])
    project.load_plan(name="WaPOR-L3")
    project.set_passwords()                  # only the logins this plan still needs
    project.run()
    transpiration = project.open("L3-T-D")   # a lazy xarray.Dataset

The folder holds the stores, which are addressed by what they hold: a second
project over another box or period can share it, and what both read is
there once. It also holds ``pywapor.json``, the revisions its recipes were
used at (:mod:`pywapor.pins`).
"""

from __future__ import annotations

import calendar
import datetime
import logging
import os

from typing import Any, Mapping, Sequence

from . import grids, pins
from . import recipe as _recipe
from .plan import RUN_OPTIONS, BoundPlan, Plan, PlanError

log = logging.getLogger(__name__)


class NotBuilt(LookupError):
    """A layer that is opened before it was run."""


class RunResult(dict):
    """What :meth:`Project.run` returns: ``{layer: built?}``, and what went wrong.

    ``failed``, ``skipped`` and ``pending`` are ``{slot: reason}``: the slots
    that could not be built, those left because one above them failed, and
    those waiting on orders at the Climate Data Store. ``stages`` holds
    cubit's own result per stage.
    """

    def __init__(self, layers: Mapping[str, bool], stages: Mapping[str, Any]):
        super().__init__(layers)
        self.stages = dict(stages)
        self.failed: dict[str, str] = {}
        self.skipped: dict[str, str] = {}
        self.pending: dict[str, str] = {}
        for stage_id, result in self.stages.items():
            for what in ("failed", "skipped", "pending"):
                for label, reason in getattr(result, what, {}).items():
                    getattr(self, what)[BoundPlan._slot_id(stage_id, label)] = reason

    @property
    def ok(self) -> bool:
        return all(self.values()) and not (self.failed or self.skipped or self.pending)

    def raise_for_failures(self) -> "RunResult":
        if not self.ok:
            raise RuntimeError(repr(self))
        return self

    def __repr__(self) -> str:
        built = [layer for layer, there in self.items() if there]
        lines = [f"{len(built)} of {len(self)} layers built: {', '.join(built) or 'none'}"]
        missing = [layer for layer, there in self.items() if not there]
        if missing:
            lines.append(f"not built: {', '.join(missing)}")
        for what, entries in (("failed", self.failed), ("skipped", self.skipped),
                              ("waiting on orders", self.pending)):
            lines += [f"{what}: {slot} ({reason})" for slot, reason in entries.items()]
        return "\n".join(lines)


def _day(value: Any) -> datetime.date:
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    text = str(value)[:10]                      # a string, numpy's datetime64, pandas' Timestamp
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"period: {value!r} is not a date (YYYY-MM-DD)") from None


def whole_dekads(period: Sequence[Any]) -> tuple[str, str]:
    """``period`` widened to whole dekads, as ``("YYYY-MM-DD", "YYYY-MM-DD")``, both days included.

    A dekad is the 1st to the 10th of a month, the 11th to the 20th, or the
    21st to its end. The layers are a value a dekad, and a dekad's value is
    of all its days.
    """
    if isinstance(period, (str, bytes)) or len(period) != 2:
        raise ValueError(f"period must be [first day, last day], got {period!r}")
    start, end = _day(period[0]), _day(period[1])
    if end < start:
        raise ValueError(f"period: its last day {end} is before its first {start}")
    first = start.replace(day=1 if start.day <= 10 else 11 if start.day <= 20 else 21)
    last = end.replace(day=10 if end.day <= 10 else 20 if end.day <= 20
                       else calendar.monthrange(end.year, end.month)[1])
    return first.isoformat(), last.isoformat()


class Project:
    """A folder, a bounding box and a period; see the module's docstring.

    ``bb`` is ``[xmin, ymin, xmax, ymax]`` in degrees. ``period`` is
    ``[first day, last day]``, both included, as dates or ``"YYYY-MM-DD"``,
    and is widened to whole dekads. ``options`` are cubit's for how a run
    goes: ``{"memory_limit_gb": 8}`` has every slot built on as many
    threads as keep it under that.
    """

    def __init__(self, folder: str | os.PathLike, bb: Sequence[float], period: Sequence[Any], *,
                 options: Mapping[str, Any] | None = None) -> None:
        self.folder = os.path.abspath(os.path.expanduser(os.fspath(folder)))
        self.bb = tuple(grids.check_bb(bb))
        self.period = whole_dekads(period)
        asked = tuple(_day(p).isoformat() for p in period)
        if asked != self.period:
            log.warning("period %s to %s widened to whole dekads: %s to %s", *asked, *self.period)
        unknown = sorted(set(options or {}) - RUN_OPTIONS)
        if unknown:
            raise ValueError(
                f"options {unknown} are not for a project: it takes how a run goes "
                f"({sorted(RUN_OPTIONS)}). What changes a value is a recipe's: "
                f"Plan.from_recipes(..., params=...)"
            )
        self.options = dict(options or {})
        self._plan: BoundPlan | None = None

    def __repr__(self) -> str:
        return (f"Project({self.folder!r}, bb={list(self.bb)}, period={list(self.period)})"
                + ("" if self._plan is None else "\n" + repr(self._plan)))

    # -- the plan ----------------------------------------------------------------

    def load_plan(self, plan: Plan | str | os.PathLike | None = None, *, name: str | None = None,
                  json: str | os.PathLike | None = None) -> BoundPlan:
        """Load a plan: a :class:`pywapor.Plan`, a named plan (``name=``) or a plan file (``json=``).

        Replaces the plan that was loaded. Each recipe is taken at the
        revision this folder has used it at before; one it has not is at
        the revision the plan says, or its latest, and the folder keeps that
        from here on. Nothing is built: :meth:`run` does that.
        """
        if sum(given is not None for given in (plan, name, json)) != 1:
            raise TypeError("load_plan takes one of: a Plan, name= or json=")
        if name is not None:
            plan = Plan.from_name(name)
        elif json is not None:
            plan = Plan.from_json(json)
        elif isinstance(plan, (str, os.PathLike)):
            text = os.fspath(plan)
            plan = Plan.from_json(text) if text.endswith(".json") else Plan.from_name(text)
        if not isinstance(plan, Plan):
            raise TypeError(f"load_plan: expected a pywapor.Plan, got {type(plan).__name__}")
        self._plan = BoundPlan(plan, self)
        return self._plan

    @property
    def plan(self) -> BoundPlan:
        """The loaded plan, over this project's box and period."""
        if self._plan is None:
            raise PlanError("no plan is loaded: project.load_plan(name='WaPOR-L3'), or a pywapor.Plan")
        return self._plan

    def upgrade(self) -> dict[str, tuple[int, int]]:
        """Move this folder to the latest revision of every recipe it has used.

        ``{recipe: (from, to)}`` for those that moved. The stores of the
        earlier revisions stay where they are, and an explicit revision in a
        plan still opens them from another folder's pins; what the new
        revisions read the same way (downloads, mostly) is not built again.
        """
        have = pins.pinned(self.folder)
        known = _recipe.index()["recipes"]
        latest = {name: _recipe.latest(name) for name in have if name in known}
        if self._plan is not None:
            for name, entry in self._plan._entries.items():
                if entry.data is not None and int(entry.data["revision"]) != latest.get(name):
                    raise PlanError(
                        f"the loaded plan holds an edited {name}@{entry.data['revision']}, which an "
                        f"upgrade to revision {latest.get(name)} would leave behind: load a plan "
                        f"without it first"
                    )
        moved = pins.move(self.folder, latest)
        if self._plan is not None:
            for entry in self._plan._entries.values():
                if entry.data is None:
                    entry.revision = None
            self._plan._rebind()
        return moved

    # -- running -----------------------------------------------------------------

    def set_passwords(self, *, again: bool = False) -> dict[str, dict]:
        """Ask for the logins the loaded plan needs and does not have; what it needs, as it stands.

        Only for the sources whose stores are not in the folder yet. A login
        is kept by lazy-dino (its credentials file, or the environment) and
        asked for once; ``again=True`` asks for every one anew. Optional:
        :meth:`run` checks the same logins before it downloads anything, and
        asks where it can.
        """
        import lazy_dino

        for provider, status in self.plan.credentials().items():
            if again or not status.get("resolved"):
                lazy_dino.login(provider)
        return self.plan.credentials()

    def live(self, **kwargs) -> Any:
        """A page that follows this project's run: cubit's live view of the loaded plan.

        Prints its address. Takes ``port``, ``host`` and ``open_browser``.
        Made for the plan as it is loaded now: call it again after changing
        the plan.
        """
        import cubit

        return cubit.LiveView(plans=list(self.plan.cubit.values()), **kwargs)

    def run(self, *layers: str) -> RunResult:
        """Build the loaded plan: download, align, model, store.

        Everything, or with ``layers`` only those and what they are made
        from (``project.run("L3-RSM-D")``). What is in the folder already is
        read, not built again, so a run that stopped goes on where it was.
        A slot that fails does not stop the others: the result says what is
        built and what is not, and why.
        """
        plan = self.plan
        made = plan.run(*layers)
        wanted = [layer for layer in (layers or plan.layers)]
        result = RunResult({layer: self._where(layer)[0].is_cached(self._where(layer)[1])
                            for layer in self._layers_of(wanted)}, made)
        pins.note(self.folder, "ran", {
            "recipes": {name: f"{name}@{revision}" for name, revision in plan.recipes.items()},
            "bb": list(self.bb), "period": list(self.period),
            "layers": dict(result),
        })
        log.info("%s", result)
        return result

    def _layers_of(self, names: Sequence[str]) -> list[str]:
        """``names`` as layers: a recipe that is not a layer itself stands for all of its own."""
        plan = self.plan
        out: list[str] = []
        for name in names:
            recipe = plan._name_in_plan(name)
            layers = plan._binding().recipes[recipe].layers
            for layer in ([name] if name in layers else list(layers)):
                if layer not in out:
                    out.append(layer)
        return out

    def _where(self, layer: str, daily: bool = False) -> tuple[Any, str, str]:
        """``(cubit plan, slot label, variable)`` of a layer."""
        plan = self.plan
        recipe = plan._binding().recipes[plan._name_in_plan(layer)]
        if layer not in recipe.layers:
            raise PlanError(f"{layer} is a recipe, not a layer: its layers are {list(recipe.layers)}")
        place = recipe.layers[layer]
        if daily:
            if "daily" not in place:
                have = [name for name, where in plan._binding().recipes.items()
                        for name, where in where.layers.items() if "daily" in where]
                raise PlanError(f"{layer} has no daily series; in this plan {have} have one")
            place = place["daily"]
        return (plan.cubit[f"{recipe.name}.{place['stage']}"], f"derived:{place['slot']}",
                place["variable"])

    def open(self, layer: str, *, daily: bool = False):
        """A layer as a lazy ``xarray.Dataset``, from the folder.

        The layer's variable under its CF-style name, on the recipe's grid,
        a step a dekad at the dekad's first day; beside it, where the recipe
        makes them, ``<name>_flag`` (how each value came to be) and
        ``<name>_distance`` (days to the nearest observation).
        ``daily=True`` gives the daily series the dekads are the mean of,
        for the layers that have one. The attributes say which recipe and
        revision made it.
        """
        cubit_plan, label, variable = self._where(layer, daily)
        if not cubit_plan.is_cached(label):
            raise NotBuilt(
                f"{layer}{' (daily)' if daily else ''} is not built for this project yet: "
                f"project.run({layer!r})"
            )
        ds = cubit_plan[label]
        keep = [variable] + [c for c in (f"{variable}_flag", f"{variable}_distance") if c in ds]
        return ds[keep].assign_attrs(self._provenance(layer, daily))

    def _provenance(self, layer: str, daily: bool) -> dict[str, str]:
        plan = self.plan
        made = plan._binding().recipes
        recipe = made[plan._name_in_plan(layer)]
        attrs = {
            "pywapor_layer": layer + (" (daily)" if daily else ""),
            "pywapor_recipe": recipe.label,
            "pywapor_recipe_hash": _recipe.content_hash(recipe.data),
        }
        if recipe.reads:
            attrs["pywapor_reads"] = ", ".join(made[name].label for name in recipe.reads)
        if recipe.params:
            attrs["pywapor_params"] = ", ".join(f"{k}={v}" for k, v in recipe.params.items())
        rules = plan.rules.get(recipe.name)
        if rules:
            attrs["pywapor_rules"] = "; ".join(rules)
        return attrs
