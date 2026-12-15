# pywapor

pywapor makes the layers of FAO's WaPOR database for an area and a period of
your choice: soil moisture, evaporation, transpiration, interception and
their quality layers, from open satellite and weather data.

Version 4 is a thin package. It ships *recipes*, one for each group of
layers, and runs them with three libraries: lazy-dino reads the data, cubit
puts it on one grid and time axis, surflux holds the models (ETLook,
SE_root). The call signatures of version 3 are gone;
[FEATURES.md](FEATURES.md) lists what each version has.

Version 4.0.0 is not released yet.

## A first run

```python
import pywapor

project = pywapor.Project(
    "pywapor_data",                        # the project folder
    [37.30, -0.76, 37.38, -0.68],          # west, south, east, north
    ["2025-01-01", "2025-01-10"],          # whole dekads; a shorter period is widened
    options={"memory_limit_gb": 8},
)
project.load_plan(name="WaPOR-L3")         # soil moisture, E, T, I, AETI and NDVI quality at 20 m
project.set_passwords()                    # asks for the logins this plan needs, once
project.live()                             # a page that follows the run (optional)
project.run()

transpiration = project.open("L3-T-D")                # dekads, a lazy xarray.Dataset
daily = project.open("L3-T-D", daily=True)            # the days they are made from
```

`examples/wapor_l3.py` is this script. The first run of a new area downloads
the thermal images of the 60 days before the period and the 70 days after
it, because the soil moisture is smoothed over them. A second period in the
same folder reuses what overlaps.

## Plans, recipes and layers

| Word | Meaning |
|---|---|
| layer | an output, by its WaPOR code: `L3-T-D` |
| recipe | how one or more layers are made. `L3-AETI-D` writes `L3-E-D`, `L3-T-D`, `L3-I-D` and `L3-AETI-D` |
| revision | a recipe's number, `L3-AETI-D@1`. A revision never changes once released |
| plan | the recipes a project builds |
| project folder | where the stores are. Several projects can share one |

```python
pywapor.plans()                                   # WaPOR-L3 and its recipes
pywapor.recipes()                                 # revisions, layers, sources and logins of each recipe

plan = pywapor.Plan.from_name("WaPOR-L3")
plan = pywapor.Plan.from_recipes(["L3-T-D"])      # a layer or a recipe; what it reads comes along
plan.add_recipe("L3-QUAL-NDVI-D")
plan.remove_recipe("L3-AETI-D")                   # and every recipe that reads it
plan.to_json("my_plan.json")                      # pywapor.Plan.from_json reads it back

project.load_plan(plan)
project.plan                                      # printed: what is on disk and what a run builds
project.plan.slots                                # every store of the plan, by name
project.plan.remove("L3-RSM-D/overpasses/raw:viirs.snpp")   # that slot and all that is made from it
project.run("L3-RSM-D")                           # one layer and what it needs
```

4.0.0 has one plan:

| Plan | Layers |
|---|---|
| `WaPOR-L3` (20 m) | `L3-RSM-D`, `L3-E-D`, `L3-T-D`, `L3-I-D`, `L3-AETI-D`, `L3-NPP-D`, `L3-QUAL-NDVI-D` |

Level 3 is made on Sentinel-2's grid, anywhere. The extent is a bounding box.
Levels 1 and 2 have no recipes yet.

## Changing a parameter

Every parameter of a recipe is written in the recipe, the models' defaults
included. To change one:

```python
full_cover = "normalized_difference_vegetation_index_at_full_vegetation"
plan = pywapor.Plan.from_recipes(["L3-RSM-D"], params={"L3-RSM-D": {full_cover: 0.9}})
plan.recipes        # {'L3-RSM-D': '1+custom.<hash>'}
```

That is a custom recipe. A name no model of the recipe takes is refused, with
the names it does take. Its layers get stores of their own, next to those
of the released revision, and share its downloads. Removing a recipe or a
slot does not make a recipe custom: what is left has the same values.

## The same numbers later

- A released revision is a file that is never edited, and a test checks its
  hash. A change to a recipe is a new revision.
- A project folder remembers the revision of each recipe it first used
  (`pywapor.json`). A later pywapor keeps building those revisions in that
  folder until you call `project.upgrade()`.
- A bug that is fixed is fixed for every revision. To get a version's bugs
  back, install that version: a released pywapor pins the exact versions of
  the libraries it was made with.
- What `open` returns carries the recipe, revision, hash and custom
  parameters as attributes, and `pywapor.json` lists every run with the
  pywapor version that made it.
- pywapor cannot keep a source from changing or going away. The downloaded
  (`raw`) stores in the project folder are the only copy that stays the
  same, so keep them with the layers that matter.

## Data and models without a project

```python
pywapor.collect.WAPOR3(["L3-AETI-D"], time_range=["2025-01-01", "2025-01-31"],
                       x_range=[37.30, 37.38], y_range=[-0.76, -0.68]).dataset
pywapor.collect.login("lsasaf")

model = pywapor.models.etlook.model(version="v2")    # also se_root, quality, cfix
model.apply_to(ds)

pywapor.browse("pywapor_data")                       # a folder's stores and runs, in the browser
```

## Development

The libraries are installed from their own repositories. Until pywapor has an
environment of its own, the tests run in the one that has them:

```bash
PYTHONPATH=src ~/miniconda3/envs/lazy_dino/bin/python -m pytest tests
```

- `recipes-src/<NAME>.json` is the short form of a recipe, as it is written.
  `tools/freeze_recipe.py` writes the released form,
  `src/pywapor/recipes/<NAME>/<N>.json`, with every default filled in and the
  hash in `src/pywapor/recipes/index.json`. `--replace` rewrites the latest
  revision, which is only right before it is released.
- `tools/public_build.py` builds the sdist and wheel of a library from the
  list of public files in its repository (`public.toml`), and fails when the
  result names anything that is not on the list.
- `./build_docs.sh` builds the documentation into `docs/_build/html`, which
  is kept in the repository: this README, the API from the docstrings
  (`docs/api.rst`) and the scripts in `examples` (`docs/examples.rst`). A new
  public name or example has to be added to those two pages, and a test says
  so. `./tag_release.sh [major|minor|patch]` builds the pages as the new
  version, commits them, tags, and pushes the branch and the tag.
- [FEATURES.md](FEATURES.md) is updated with every change of what the package
  can do, [CHANGELOG.md](CHANGELOG.md) with every release.
