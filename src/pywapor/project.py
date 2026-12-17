"""A project: a folder, a bounding box and a period, and the recipes loaded into it::

    project = pywapor.Project("/data/mwea", [37.25, -0.81, 37.46, -0.60],
                              ["2025-01-01", "2025-03-31"])
    project.load_recipe_set("WaPOR3-L3-D")
    project.set_passwords()                  # only the logins this plan still needs
    project.run()
    transpiration = project.open("L3-T-D")   # a lazy xarray.Dataset

The folder holds the stores, which are addressed by what they hold: a second
project over another box or period can share it, and what both read is
there once. It also holds ``pywapor.json``, the revisions its recipes were
used at (:mod:`pywapor.pins`), and in ``logs`` a file for each of the last
runs (:mod:`pywapor.runlog`).
"""

from __future__ import annotations

import calendar
import datetime
import logging
import os
import warnings

from typing import Any, Mapping, Sequence

from . import collect, grids, pins, runlog, updates
from . import recipe as _recipe
from .plan import RUN_OPTIONS, Plan, PlanError
from .recipe_set import RecipeSet

log = logging.getLogger(__name__)

#: A dekad of a layer with values on less of the box than this is told of after a run.
SPARSE = 0.1


class NotBuilt(LookupError):
    """A layer that is opened before it was run."""


class RunResult(dict):
    """What :meth:`Project.run` returns: ``{layer: built?}``, and what went wrong.

    ``failed``, ``skipped`` and ``pending`` are ``{slot: reason}``: the slots
    that could not be built, those left because one above them failed, and
    those waiting on orders at the Climate Data Store. ``stages`` holds
    the result of each stage, and ``log`` is the path of the run's log file,
    with every error in full.

    ``empty`` is ``{layer: what it lacks}``: the layers that were built and have
    few or no values, in all or some of their dekads. A run that went well can
    make them, from a source that has nothing there, so ``ok`` does not look at it.
    """

    def __init__(self, layers: Mapping[str, bool], stages: Mapping[str, Any], log: str | None = None,
                 empty: Mapping[str, str] | None = None):
        super().__init__(layers)
        self.log = log
        self.empty: dict[str, str] = dict(empty or {})
        self.stages = dict(stages)
        self.failed: dict[str, str] = {}
        self.skipped: dict[str, str] = {}
        self.pending: dict[str, str] = {}
        for stage_id, result in self.stages.items():
            for what in ("failed", "skipped", "pending"):
                for label, reason in getattr(result, what, {}).items():
                    getattr(self, what)[Plan._slot_id(stage_id, label)] = reason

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
        lines += [f"built, but {layer} has {what}" for layer, what in self.empty.items()]
        for what, entries in (("failed", self.failed), ("skipped", self.skipped),
                              ("waiting on orders", self.pending)):
            lines += [f"{what}: {slot} ({reason})" for slot, reason in entries.items()]
        if self.log and (self.failed or self.skipped):
            lines.append(f"details: {self.log}")
        return "\n".join(lines)


def _lacks_values(layer) -> str | None:
    """What a layer (a ``DataArray``) is short of, as the end of "it has ..."; None when it is filled.

    Counted a dekad, over the box: one with values on less than :data:`SPARSE`
    of it is short.
    """
    there = layer.notnull().mean([dim for dim in layer.dims if dim != "time"]).compute()
    there = there.expand_dims("time") if "time" not in there.dims else there
    few = there.values < SPARSE
    if not few.any():
        return None
    if not there.values.any():
        return "no values"
    if few.all():
        return f"values on {100 * float(there.mean()):.1f}% of the box"
    days = [str(day)[:10] for day in there.time.values[few]]
    more = f" and {len(days) - 5} more" if len(days) > 5 else ""
    return f"few or no values in {len(days)} of its {few.size} dekads: {', '.join(days[:5])}{more}"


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


def _renamed(old: str, new: str) -> None:
    # A FutureWarning: a DeprecationWarning is hidden unless the caller is __main__.
    warnings.warn(f"project.{old}() is now project.{new}(); the old name goes in pywapor 4.0.0",
                  FutureWarning, stacklevel=3)


class Project:
    """A folder, a bounding box and a period; see the module's docstring.

    ``bb`` is ``[xmin, ymin, xmax, ymax]`` in degrees. ``period`` is
    ``[first day, last day]``, both included, as dates or ``"YYYY-MM-DD"``,
    and is widened to whole dekads. ``options`` say how a run goes, not
    what it makes: ``{"memory_limit_gb": 8}`` has every slot built on as many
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
                f"RecipeSet.from_recipes(..., params=...)"
            )
        self.options = dict(options or {})
        self._plan: Plan | None = None
        updates.check()

    def __repr__(self) -> str:
        return (f"Project({self.folder!r}, bb={list(self.bb)}, period={list(self.period)})"
                + ("" if self._plan is None else "\n" + repr(self._plan)))

    # -- the plan ----------------------------------------------------------------

    def load_recipe_set(self, recipe_set: RecipeSet | str | os.PathLike | None = None, *, name: str | None = None,
                        json: str | os.PathLike | None = None) -> Plan:
        """Load a recipe set, and make the project's plan of it: a named one, a file (``.json``) or a :class:`pywapor.RecipeSet`.

        ``name=`` and ``json=`` say which of the first two is meant.

        Replaces the recipes that were loaded. Each is taken at the
        revision this folder has used it at before; one it has not is at
        the revision the set says, or its latest, and the folder keeps that
        from here on. Nothing is built: :meth:`run` does that.
        """
        if sum(given is not None for given in (recipe_set, name, json)) != 1:
            raise TypeError("load_recipe_set takes one of: a RecipeSet, name= or json=")
        if name is not None:
            recipe_set = RecipeSet.from_name(name)
        elif json is not None:
            recipe_set = RecipeSet.from_json(json)
        elif isinstance(recipe_set, (str, os.PathLike)):
            text = os.fspath(recipe_set)
            recipe_set = RecipeSet.from_json(text) if text.endswith(".json") else RecipeSet.from_name(text)
        if not isinstance(recipe_set, RecipeSet):
            raise TypeError(f"load_recipe_set: expected a pywapor.RecipeSet, got {type(recipe_set).__name__}")
        self._plan = Plan(recipe_set, self)
        return self._plan

    def load_recipes(self, recipes: RecipeSet | str | os.PathLike | None = None, **kwargs) -> Plan:
        """The old name of :meth:`load_recipe_set`, until 4.0.0."""
        _renamed("load_recipes", "load_recipe_set")
        return self.load_recipe_set(recipes, **kwargs)

    def add_recipe(self, name: str, revision: int | None = None,
                   params: Mapping[str, Any] | None = None) -> Plan:
        """Add a recipe, and those it reads, to the plan; the plan.

        ``project.add_recipe("WaPOR3-L3-D-reference")`` has a run download WaPOR's own
        layers too. As ``project.plan.add_recipe``, but also without a plan:
        it then makes one of this recipe alone.
        """
        if self._plan is None:
            return self.load_recipe_set(RecipeSet().add_recipe(name, revision, params))
        self._plan.add_recipe(name, revision, params)
        return self._plan

    def remove_recipe(self, name: str) -> list[str]:
        """Remove a recipe from the plan, and every recipe that reads it; the names removed.

        ``project.remove_recipe("L3-ndvi_quality")`` has a run leave that layer out.
        As ``project.plan.remove_recipe``. What is in the folder already stays there.
        """
        return self.plan.remove_recipe(name)

    @property
    def plan(self) -> Plan:
        """What a run builds: the loaded recipes over this project's box and period."""
        if self._plan is None:
            raise PlanError("no plan is loaded: project.load_recipe_set('WaPOR3-L3-D')")
        return self._plan

    def upgrade_recipes(self) -> dict[str, tuple[int, int]]:
        """Move this folder to the latest revision of every recipe it has used.

        ``{recipe: (from, to)}`` for those that moved. The stores of the
        earlier revisions stay where they are, and an explicit revision in a
        recipe set still opens them from another folder's pins; what the new
        revisions read the same way (downloads, mostly) is not built again.
        """
        have = pins.pinned(self.folder)
        known = _recipe.index()["recipes"]
        latest = {name: _recipe.latest(name) for name in have if name in known}
        if self._plan is not None:
            for name, entry in self._plan._entries.items():
                if entry.data is not None and int(entry.data["revision"]) != latest.get(name):
                    raise PlanError(
                        f"the loaded recipes hold an edited {name}@{entry.data['revision']}, which an "
                        f"upgrade to revision {latest.get(name)} would leave behind: load a recipe set "
                        f"without it first"
                    )
        moved = pins.move(self.folder, latest)
        if self._plan is not None:
            for entry in self._plan._entries.values():
                if entry.data is None:
                    entry.revision = None
            self._plan._rebind()
        return moved

    def upgrade(self) -> dict[str, tuple[int, int]]:
        """The old name of :meth:`upgrade_recipes`, until 4.0.0."""
        _renamed("upgrade", "upgrade_recipes")
        return self.upgrade_recipes()

    # -- running -----------------------------------------------------------------

    def set_passwords(self, *, again: bool = False) -> dict[str, dict]:
        """Ask for the logins the plan needs and does not have; what it needs, as it stands.

        Only for the sources whose stores are not in the folder yet. A login
        is kept in a credentials file, or read from the environment, and
        asked for once; ``again=True`` asks for every one anew. Optional:
        :meth:`run` checks the same logins before it downloads anything, and
        asks where it can.
        """
        for provider, status in self.plan._credentials().items():
            if again or not status.get("resolved"):
                collect.login(provider)
        return self.plan._credentials()

    def live(self, **kwargs) -> Any:
        """A page that follows this project's run.

        Prints its address. Takes ``port``, ``host`` and ``open_browser``.
        Made for the plan as it is now: call it again after changing it.
        """
        import cubit

        return cubit.LiveView(plans=list(self.plan._cubit.values()), **{"name": "pywapor", **kwargs})

    def run(self, *layers: str) -> RunResult:
        """Build the plan: download, align, model, store.

        Everything, or with ``layers`` only those and what they are made
        from (``project.run("L3-RSM-D")``). What is in the folder already is
        read, not built again, so a run that stopped goes on where it was.
        A slot that fails does not stop the others: the result says what is
        built and what is not, and why.

        Before anything is ordered or downloaded, the days the run reads
        are compared with those each source has, and :class:`pywapor.NoData` names
        every source that falls short. A run reads more days than the period's:
        the smoothing takes those before and after it. What a source has is
        looked up, which takes some seconds; where that fails the run goes on.

        Every run has a log file in the folder, ``logs/<when>_<process>.log``:
        the steps, the warnings and each error in full, without logins. It is
        the file to send with a question. The last 20 are kept.

        A layer can be built and have nothing in it, where a source has no
        values for the box. The layers of the run are looked at for that at its
        end: a warning names them, and the first inputs that have no values
        either. ``result.empty`` has the layers.
        """
        plan = self.plan
        plan._stages_of(layers)                # a layer there is not: say so before a log is made of it
        recipes = {name: f"{name}@{revision}" for name, revision in plan.recipes.items()}
        about = {
            "folder": self.folder, "bb": list(self.bb), "period": " to ".join(self.period),
            "recipes": ", ".join(recipes.values()), "layers": ", ".join(layers or plan.layers),
            "options": self.options,
        }
        with runlog.writing(self.folder, about) as path:
            made = plan._run(*layers)
            result = RunResult({layer: self._where(layer)[0].is_cached(self._where(layer)[1])
                                for layer in (layers or plan.layers)}, made, log=path)
            result.empty = self._empty([layer for layer, built in result.items() if built])
            pins.note(self.folder, "ran", {
                "recipes": recipes,
                "bb": list(self.bb), "period": list(self.period),
                "layers": dict(result),
            })
            log.info("%s", result)
        if path and (result.failed or result.skipped):
            log.warning("some of this run failed. Details: %s", path)
        return result

    def _empty(self, layers: Sequence[str]) -> dict[str, str]:
        """``{layer: what it lacks}`` of the built ``layers`` with few or no values, and a warning that says so.

        Looking never stops a run: a layer that cannot be read is left out.
        """
        found: dict[str, str] = {}
        inputs: dict[str, None] = {}
        for layer in layers:
            try:
                what = _lacks_values(self.open(layer)[self._where(layer)[2]])
                if what:
                    found[layer] = what
                    inputs.update(dict.fromkeys(self.plan._inputs_without_values(layer)))
            except Exception:
                log.info("%s could not be looked at for missing values", layer, exc_info=True)
        if found:
            text = "; ".join(f"{layer} has {what}" for layer, what in found.items())
            why = (f" These inputs have no values for this box and period: {', '.join(inputs)}."
                   if inputs else "")
            log.warning("built, but with little or nothing in it: %s.%s", text, why)
        return found

    def _where(self, layer: str, daily: bool = False) -> tuple[Any, str, str]:
        """``(cubit plan, slot label, variable)`` of a layer."""
        plan = self.plan
        recipe = plan._binding().recipes[plan._maker(layer)]
        place = recipe.layers[layer]
        if daily:
            if "daily" not in place:
                have = [name for name, where in plan._binding().recipes.items()
                        for name, where in where.layers.items() if "daily" in where]
                raise PlanError(f"{layer} has no daily series; here {have} have one")
            place = place["daily"]
        return (plan._cubit[f"{recipe.name}.{place['stage']}"], f"derived:{place['slot']}",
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
        recipe = made[plan._maker(layer)]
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
