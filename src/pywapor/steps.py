"""The steps a recipe's derived slots are made of.

What the recipe scripts held as functions of the cube -- run the model, carry
the smoother's weights along, take the dekad's mean, cut it off as WaPOR
stores it -- is here once, under a name, and a recipe lists the names with
their arguments::

    "steps": [
        {"step": "model", "model": "se_root", "args": {"version": "v3"},
         "params": {...}, "units": "convert"},
        {"step": "keep", "variables": ["sensor_zenith_angle", "distance_to_cloud"]}
    ]

A step is ``func(ds, cube, **arguments) -> ds``: ``cube`` is the stage's cube
as it came, ``ds`` what the steps before it made of it (the cube itself for
the first). Every step is lazy.

A step whose values change for the same arguments, because it was wrong,
gets a higher ``version``; the version is in the key of every derived slot
made with it (:func:`key`), so those are built again. A step whose *method*
changes gets an argument for it instead, and the old behaviour stays the
default: a released recipe names its arguments and must keep its numbers.
"""

from __future__ import annotations

import json

from typing import Any, Callable, Mapping, Sequence

STEPS: dict[str, Callable] = {}
VERSIONS: dict[str, int] = {}


def step(name: str, version: int = 1) -> Callable:
    def register(func: Callable) -> Callable:
        if name in STEPS:
            raise RuntimeError(f"step {name!r} is already registered")
        STEPS[name] = func
        VERSIONS[name] = version
        return func
    return register


def _arguments(spec: Mapping) -> dict:
    return {k: v for k, v in spec.items() if k not in ("step", "comment")}


def check(steps: Sequence[Mapping]) -> None:
    unknown = sorted({s["step"] for s in steps} - set(STEPS))
    if unknown:
        raise ValueError(f"unknown step(s) {unknown}; there are {sorted(STEPS)}")


def run(steps: Sequence[Mapping], cube):
    """``steps`` applied to ``cube``, in order."""
    check(steps)
    ds = cube
    for spec in steps:
        ds = STEPS[spec["step"]](ds, cube, **_arguments(spec))
    return ds


def variables_after(steps: Sequence[Mapping], have) -> set[str]:
    """The variable names ``ds`` holds after ``steps``, from those the cube has: names only, nothing is run.

    For the steps that say so in their arguments; a ``model`` adds its outputs.
    """
    have = set(have)
    for spec in steps:
        name = spec["step"]
        if name == "rename":
            have = {spec["names"].get(v, v) for v in have}
        elif name == "select":
            have = set(spec["variables"])
        elif name == "keep":
            have |= set(spec["variables"])
        elif name == "sum":
            have.add(spec["name"])
        elif name == "seen_on_land":
            have = {spec["name"]}
        elif name == "fill_from":
            have -= set(spec["variables"].values())
        elif name == "model":
            have |= set(spec.get("outputs") or ())
    return have


def key(steps: Sequence[Mapping]) -> str:
    """What these steps compute, as text for a slot's key.

    The steps with their arguments, each step's version, and the version of
    the models when one runs: a fix in any of them moves the slot.
    """
    check(steps)
    parts = [json.dumps([{"step": s["step"], **_arguments(s)} for s in steps],
                        sort_keys=True, separators=(",", ":"))]
    parts.append("steps " + ",".join(
        f"{name}:{VERSIONS[name]}" for name in sorted({s["step"] for s in steps})))
    if any(s["step"] == "model" for s in steps):
        import surflux

        parts.append(f"surflux {surflux.__version__}")
    return " | ".join(parts)


def dekad_of(time):
    """Each time step's dekad as the date of its first day: the 1st, 11th or 21st."""
    import pandas as pd

    day = time.dt.day
    start = time.dt.floor("D") - pd.to_timedelta((day - 1) % 10 + 10 * (day == 31), "D")
    return start.rename("dekad")


# -- the steps -------------------------------------------------------------------

@step("model")
def _model(ds, cube, *, model: str, args: Mapping | None = None, params: Mapping | None = None,
           outputs: Sequence[str] | None = None, units: str = "check",
           given: Sequence[str] | None = None):
    """A surflux model over ``ds``: ``surflux.<model>.model(**args)``.

    ``params`` are surflux's: values that stand in for the data, the model's
    calculations and its defaults. A frozen recipe lists every default the
    run takes there, so a default that changes in surflux does not move it.

    ``given`` names variables of ``ds`` the model would calculate and takes
    as they are instead: a dekad's mean of something an earlier stage made
    per day. In the model's own units, which is what it made them in.
    """
    import surflux

    made = getattr(surflux, model).model(**dict(args or {}))
    taken = {name: ds[name] for name in given or ()}
    return made.apply_to(ds, outputs=None if outputs is None else list(outputs),
                         params={**dict(params or {}), **taken}, units=units)


@step("keep")
def _keep(ds, cube, *, variables: Sequence[str]):
    """``ds`` with these variables of the cube beside it, as they came."""
    return ds.assign({name: cube[name] for name in variables})


@step("select")
def _select(ds, cube, *, variables: Sequence[str]):
    """Only these variables of ``ds``."""
    return ds[list(variables)]


@step("rename")
def _rename(ds, cube, *, names: Mapping[str, str]):
    """``ds`` with variables renamed, ``{old: new}``."""
    return ds.rename(dict(names))


@step("fill_from")
def _fill_from(ds, cube, *, variables: Mapping[str, str]):
    """``{variable: stand-in}``: each variable, with its stand-in's values where any of them has none.

    For a source that does not cover every place, and a coarser one that
    does. The variables are one set: a pixel where one of them is missing
    takes the stand-ins of all, so no pixel mixes the two sources. The
    stand-ins are left out of what comes after.
    """
    import functools
    import operator

    there = functools.reduce(operator.and_, (ds[name].notnull() for name in variables))
    filled = {name: ds[name].where(there, ds[other]).assign_attrs(ds[name].attrs)
              for name, other in variables.items()}
    return ds.assign(filled).drop_vars(list(variables.values()))


@step("scale_by_count_before")
def _scale_by_count_before(ds, cube, *, variable: str, count: str, full: float, before: str):
    """``variable`` times ``count / full`` on the time steps before ``before``.

    IMERG's microwave-only rain: until 1 June 2024 WaPOR's day is the sum of
    the half hours with a pass, not their mean rate, so the mean rate is
    brought back to that sum with the number of half hours over 48.
    """
    import numpy as np

    factor = (ds[count] / full).where(ds.time < np.datetime64(before), 1)
    return ds.assign({variable: (ds[variable] * factor).assign_attrs(ds[variable].attrs)})


@step("dekad_mean")
def _dekad_mean(ds, cube, *, skipna: bool = True):
    """The mean of each dekad's time steps, at the dekad's first day."""
    return ds.groupby(dekad_of(ds.time)).mean(skipna=skipna).rename(dekad="time")


@step("floor")
def _floor(ds, cube, *, precision: float, variables: Sequence[str] | None = None,
           epsilon: float = 0.0, clip_min: float | None = None):
    """Values cut off at ``precision``, as WaPOR's integer layers store them.

    ``floor(x / precision + epsilon) * precision``, after a clip at
    ``clip_min`` where one is given (an unsigned layer holds no negative
    mean). Over ``variables``, or every variable of ``ds``.
    """
    import numpy as np

    names = list(ds.data_vars) if variables is None else list(variables)
    scale = round(1 / precision)
    out = {}
    for name in names:
        values = ds[name] if clip_min is None else ds[name].clip(min=clip_min)
        out[name] = (np.floor(values * scale + epsilon) / scale).assign_attrs(ds[name].attrs)
    return ds.assign(out)


@step("sum")
def _sum(ds, cube, *, name: str, of: Sequence[str]):
    """A variable ``name``: the sum of the variables ``of``, described as itself."""
    import cubit

    total = sum(ds[v] for v in of)
    # xarray hands on the attributes of the variables added, so AETI was
    # called interception.
    units = {ds[v].attrs.get("units") for v in of}
    total.attrs = {"units": units.pop()} if len(units) == 1 and None not in units else {}
    registry = cubit.Registry.load()
    if name in registry.info_table:
        info = registry.info(name)
        total.attrs.update(short_name=info.short_name, long_name=info.long_name)
    total.attrs["source_data"] = list(of)
    return ds.assign({name: total})


@step("where_not")
def _where_not(ds, cube, *, mask: str, equals: Any, value: Any):
    """``ds`` with ``value`` where the cube's ``mask`` equals ``equals``."""
    return ds.where(cube[mask] != equals, value)


@step("seen_on_land")
def _seen_on_land(ds, cube, *, classes: str, land: Sequence[int], flag: str, radius: float, name: str):
    """A variable ``name``, alone: 1 where a pass sees the pixel, NaN where it does not.

    Seen is: the class in ``classes`` is one of ``land``, and no pixel that
    ``flag`` marks lies within ``radius`` pixels, the radius itself
    included. A margin on the cube's grid, which cubit's masks, drawn on a
    product's own grid, do not give.
    """
    import numpy as np
    import xarray as xr

    from scipy import ndimage

    flagged = ds[flag].chunk({"y": -1, "x": -1})
    beyond = xr.apply_ufunc(
        lambda marked: ndimage.distance_transform_edt(marked == 0) > radius, flagged,
        input_core_dims=[["y", "x"]], output_core_dims=[["y", "x"]], vectorize=True,
        dask="parallelized", output_dtypes=[bool],
    )
    seen = ds[classes].isin(list(land)) & beyond
    return xr.where(seen, 1.0, np.nan).to_dataset(name=name)
