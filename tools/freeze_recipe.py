"""Freeze a recipe's authoring form into a revision.

    python tools/freeze_recipe.py L3-etlook            # the next revision
    python tools/freeze_recipe.py L3-etlook --replace  # the latest again: before its release only

Reads ``recipes-src/<NAME>.json`` and writes
``src/pywapor/recipes/<NAME>/<N>.json`` with everything the authoring form
leaves to the libraries written out, so that a default changing there later
does not move this revision:

* every ``model`` step gets the model's arguments as its signature has them,
  its outputs, and in ``params`` every default the run would take (surflux's
  own answer: ``Model.plan(...).defaults`` for the variables the stage's
  cube holds);
* ``registry`` gets the entries of cubit's ``variables.json`` for the
  products the configs name and cubit's ``variable_info.json``, without their
  comments, which are notes on cubit and not on the recipe. What the authoring
  form has in a ``registry`` of its own is added: a layer cubit does not list;
* ``reads`` gets the revisions of the recipes it reads.

Then ``index.json`` gets the revision's sha256, the sources it reads and the
logins those need (the revision planned over its ``example`` box, offline). A released revision is never
written again: ``--replace`` is for the time before a release, and the hash
lock (``pywapor.recipe.check_index``) is what holds after it.

Run it where cubit and surflux are the versions the revision is made with.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "recipes-src"
OUT = ROOT / "src" / "pywapor" / "recipes"

#: What surflux derives from a cube's coordinates when they are not in it.
FROM_COORDINATES = {"latitude", "longitude", "day_of_year", "year", "decimal_hour_utc"}
NOT_VARIABLES = {"masks", "ranges", "time", "comment"}


def cube_variables(config: dict) -> set[str]:
    return set(config) - NOT_VARIABLES


def fill_model(step: dict, available: set[str]) -> None:
    import surflux

    make = getattr(surflux, step["model"]).model
    signature = inspect.signature(make)
    args = {name: p.default for name, p in signature.parameters.items()
            if p.default is not inspect.Parameter.empty}
    args.update(step.get("args", {}))
    step["args"] = args
    model = make(**args)
    if step.get("outputs") is None:
        step["outputs"] = list(model.default_outputs)
    params = dict(step.get("params", {}))
    plan = model.plan(step["outputs"], available | FROM_COORDINATES,
                      overrides={*params, *step.get("given", ())})
    for name, inp in plan.defaults.items():
        params.setdefault(name, inp.default)
    step["params"] = dict(sorted(params.items()))
    step.setdefault("units", "check")


def fill_steps(stage: dict) -> None:
    from pywapor import steps

    for slot in stage.get("derive", ()):
        for i, step in enumerate(slot["steps"]):
            if step["step"] == "model":
                fill_model(step, steps.variables_after(slot["steps"][:i], cube_variables(stage["config"])))


def product_ids(data: dict, known: set[str]) -> set[str]:
    """Every registry product the configs and the rules name."""
    found: set[str] = set()

    def of(text: str) -> None:
        if text in known:
            found.add(text)
            return
        # "sentinel-2-aws.20m.surface_bidirectional_reflectance_blue": a product's variable
        for pid in known:
            if text.startswith(pid + "."):
                found.add(pid)

    def walk(value) -> None:
        if isinstance(value, str):
            of(value)
        elif isinstance(value, dict):
            for key, inner in value.items():
                if key == "comment":
                    continue
                of(key)
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    for stage in data["stages"]:
        walk(stage["config"])
    for rule in data.get("rules", ()):
        walk(rule.get("set"))
    return found


def without_comments(value):
    """The same JSON without its notes: cubit takes any key that starts with "comment" for one."""
    if isinstance(value, dict):
        return {k: without_comments(v) for k, v in value.items() if not k.startswith("comment")}
    if isinstance(value, list):
        return [without_comments(v) for v in value]
    return value


def registry_of(data: dict) -> dict:
    from importlib import resources

    cubit_files = resources.files("cubit")
    variables = json.loads((cubit_files / "variables.json").read_text(encoding="utf8"))
    info = json.loads((cubit_files / "variable_info.json").read_text(encoding="utf8"))
    ids = product_ids(data, set(variables["products"]))
    own = data.get("registry", {})
    for pid, names in own.get("products", {}).items():
        variables["products"][pid]["variables"].update(names)
    info["variables"].update(own.get("variable_info", {}))
    return {
        "comment": "Copied from cubit's variables.json and variable_info.json when this revision was frozen, "
                   "without their comments.",
        "variables": {"schema_version": variables["schema_version"],
                      "products": {pid: without_comments(variables["products"][pid]) for pid in sorted(ids)}},
        "variable_info": without_comments(info),
    }


def freeze(name: str, revision: int, index: dict) -> dict:
    data = copy.deepcopy(json.loads((SRC / f"{name}.json").read_text(encoding="utf8")))
    data["revision"] = revision
    for read in list(data.get("reads", {})):
        if data["reads"][read] is None:
            revisions = index["recipes"].get(read, {}).get("revisions", {})
            if not revisions:
                raise SystemExit(f"{name} reads {read}, which has no revision yet: freeze {read} first")
            data["reads"][read] = max(int(r) for r in revisions)
    for stage in data["stages"]:
        fill_steps(stage)
    data["registry"] = registry_of(data)
    order = ["format", "recipe", "revision", "level", "model", "variant", "title", "comment", "grid", "example", "reads", "rules",
             "stages", "layers", "registry"]
    return {key: data[key] for key in order if key in data}


def read_with(name: str, revision: int) -> dict:
    """The sources a frozen revision reads and the logins those need, for the index.

    The logins are cubit's own answer: the revision is planned over its
    example box, offline, and every slot says which providers it reads with.
    """
    import tempfile

    import pywapor

    from pywapor import recipe

    recipe.index.cache_clear()
    recipe._text.cache_clear()
    data = recipe.released(name, revision)
    with tempfile.TemporaryDirectory() as folder:
        project = pywapor.Project(folder, data["example"]["bb"], data["example"]["period"],
                                  options={"progress": False})
        plan = project.load_recipe_set(pywapor.RecipeSet.from_recipes([name], revisions={name: revision}))
        logins = sorted({provider for stage_id, made in plan._cubit.items() if stage_id.startswith(name + ".")
                         for stage in made.stages.values() if stage.owner is None
                         for provider in stage.providers})
    return {"sources": sorted(data["registry"]["variables"]["products"]), "logins": logins}


def main() -> None:
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--replace", action="store_true",
                        help="write the latest revision again instead of a new one")
    options = parser.parse_args()

    index_path = OUT / "index.json"
    index = json.loads(index_path.read_text(encoding="utf8")) if index_path.exists() else {
        "format": 1, "recipes": {}, "recipe_sets": {}}
    for name in options.names:
        entry = index["recipes"].setdefault(name, {"revisions": {}})
        existing = sorted(int(r) for r in entry["revisions"])
        revision = (existing[-1] if existing and options.replace else (existing[-1] + 1 if existing else 1))
        data = freeze(name, revision, index)
        text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
        path = OUT / name / f"{revision}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
        entry.update(level=data["level"], model=data["model"], title=data.get("title", ""), layers=sorted(data["layers"]))
        entry["revisions"][str(revision)] = {
            "sha256": hashlib.sha256(text.encode("utf8")).hexdigest(), "retired": None}
        print(f"froze {name}@{revision} -> {path.relative_to(ROOT)}")

    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    for name in options.names:
        revision = max(int(r) for r in index["recipes"][name]["revisions"])
        index["recipes"][name]["revisions"][str(revision)].update(read_with(name, revision))

    sets_path = SRC / "recipe_sets.json"
    if sets_path.exists():
        sets = json.loads(sets_path.read_text(encoding="utf8"))
        index["recipe_sets"] = {label: [r for r in recipes if r in index["recipes"]]
                                for label, recipes in sets.items() if label != "comment"}
    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
