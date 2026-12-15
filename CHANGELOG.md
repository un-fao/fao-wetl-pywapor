# Changelog

Each release lists what is new, the recipe revisions it adds, and the fixes
that change the values of revisions that exist already.

## 4.0.0 (not released)

pywapor 4 is a new package under the old name. Its download,
alignment and model code is new, and what it makes is written down in recipes.
The API of version 3 is gone.

### New

- `pywapor.Project(folder, bb, period)` with `load_recipes`, `set_passwords`,
  `live`, `run`, `open` and `upgrade`.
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

### Recipe revisions

| Recipe | Revision | Layers |
|---|---|---|
| `L3-se_root` | 1 | `L3-RSM-D` |
| `L3-etlook` | 1 | `L3-E-D`, `L3-T-D`, `L3-I-D`, `L3-AETI-D` |
| `L3-cfix` | 1 | `L3-NPP-D` |
| `L3-ndvi_quality` | 1 | `L3-QUAL-NDVI-D` |

### Not in this version

WaPOR 2, near-real-time recipes, summaries, side-loading of own data, polygon
extents, reference evapotranspiration as a layer, levels 1 and 2, netCDF
output.
