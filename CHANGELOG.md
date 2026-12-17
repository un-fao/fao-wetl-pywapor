# Changelog

Each release lists what is new, the recipe revisions it adds, and the fixes
that change the values of revisions that exist already.

## 4.0.0 (not released)

pywapor 4 is a new package under the old name. Its download,
alignment and model code is new, and what it makes is written down in recipes.
The API of version 3 is gone.

### New

- `pywapor.Project(folder, bb, period)` with `load_recipe_set`, `add_recipe`,
  `remove_recipe`, `set_passwords`, `live`, `run`, `open` and `upgrade_recipes`.
- `pywapor.RecipeSet`: `from_name`, `from_layers`, `from_recipes`, `from_json`,
  `add_recipe`, `remove_recipe`, `remove_slot`, `to_json`. Loaded into a project
  it is `project.plan`, which also has `slots` and `status`.
- `pywapor.recipe_sets()`, `pywapor.recipes()`, `pywapor.browse(folder)`.
- `pywapor.collect`: the data sources. `pywapor.models`: the models `etlook`,
  `se_root`, `quality` and `cfix`.
- Recipes are named after their level and model (`L3-etlook`), layers have
  WaPOR's codes (`L3-T-D`).
- Recipes are data with numbered revisions that never change. A project
  folder pins the revision of each recipe it uses, in `pywapor.json`.
- The first project of a session looks on PyPI for a newer pywapor, and warns
  when there is one. `PYWAPOR_NO_UPDATE_CHECK=1` turns that off.
- Daily values with `project.open(layer, daily=True)`.
- Every run writes a log file in `<folder>/logs`: the versions, the steps, the
  warnings and every error in full, with logins masked. The last 20 are kept.
  `project.run()` returns its path as `.log`.
- A run warns about layers that were built and have few or no values, and names
  the inputs that have none. `project.run()` returns the layers as `.empty`.

- `L3-se_root` reads WaPOR's global level 1 albedo maps too, and takes those
  where the level 2 maps have no values, as in Vietnam. Until 4.0.0rc5 the soil
  moisture there, and what is made from it, came out empty.

### Recipe revisions

| Recipe | Revision | Layers |
|---|---|---|
| `L3-se_root` | 1 | `L3-RSM-D` |
| `L3-etlook` | 1 | `L3-E-D`, `L3-T-D`, `L3-I-D`, `L3-AETI-D` |
| `L3-cfix` | 1 | `L3-NPP-D` |
| `L3-ndvi_quality` | 1 | `L3-QUAL-NDVI-D` |
| `WaPOR3-L3-D-reference` | 1 | WaPOR's own: `L3-RSM-D-reference`, `L3-E-D-reference`, `L3-T-D-reference`, `L3-I-D-reference`, `L3-AETI-D-reference`, `L3-NPP-D-reference`, `L3-QUAL-NDVI-D-reference` |

### Since 4.0.0rc4

- `L3-AETI-D` is described as evapotranspiration and interception; its
  attributes called it "Daily interception". The values are the same, and a
  layer that is built already keeps the old description.

### Since 4.0.0rc3

No value and no store changes: a project folder of rc2 or rc3 goes on as it is.

- `project.load_recipes()` is now `project.load_recipe_set()`: it takes one
  recipe set, and replaces the one that was loaded. `project.upgrade()` is now
  `project.upgrade_recipes()`: it moves a project folder to the latest recipe
  revisions, not pywapor to its latest version. The old names still work in this
  release candidate, with a warning, and are gone in 4.0.0.
- `project.remove_recipe(name)`, beside `project.add_recipe(name)`: the same as
  `project.plan.remove_recipe(name)`.
- Some projects could not build their ERA5 data, and so none of the layers made
  from it: the run failed with "would overlap multiple Dask chunks", each time
  again. Whether it happened depended on the box and the period. Run such a
  project again: it goes on from what it has.
- `L3-ndvi_quality` no longer downloads Sentinel-2 again where the folder has it
  already, read for another recipe over a longer period.
- A run that is interrupted while a model runs goes on from the time steps it has
  written. It used to start that model again.

### Since 4.0.0rc2

No value and no store changes: a project folder of rc2 goes on as it is.

- The recipe set `WaPOR-L3` is now called `WaPOR3-L3-D`: change the name in
  `project.load_recipes(...)`. Its recipes are the same.
- `project.add_recipe("WaPOR3-L3-D-reference")` has a run download WaPOR's own level 3
  layers for the project's box and period too, to compare with.
- A run places all its orders at the Climate Data Store before it builds
  anything, and places and downloads the rest while it builds. Those for
  `L3-NPP-D` used to wait until the other layers were done.
- Reading Sentinel-2 no longer takes more and more memory during a run (with
  GDAL 3.13).
- An incomplete or wrong reply from NASA's VIIRS archive is asked for again. One
  such reply could fail every layer that needs VIIRS.
- A `PROJ_DATA` left by another conda environment no longer makes pywapor build a
  finished project again: it uses the projections of its own environment, with a
  warning, or stops and says what to do.
- A run that needs days a source has no data for stops before it orders or
  downloads anything, and names every such source with its dates and the periods
  that can be run. It used to fail only when it came to that source. The days
  the smoothing reads before and after the period count too.
- The page that follows a run (`project.live()`) has a queue: what is built, what
  is building, what comes next and what each slot waits for. It can also draw
  each recipe as one graph.

### Not in this version

WaPOR 2, near-real-time recipes, summaries, side-loading of own data, polygon
extents, reference evapotranspiration as a layer, levels 1 and 2, netCDF
output.
