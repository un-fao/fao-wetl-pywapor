# Changelog

Each release lists what is new, the recipe revisions it adds, and the fixes
that change the values of revisions that exist already.

## 4.0.0 (not released)

pywapor 4 is a new package under the old name. It runs recipes with
lazy-dino (data), cubit (grid and time axis) and surflux (models) in place of
its own download, alignment and model code. The API of version 3 is gone;
[FEATURES.md](FEATURES.md) compares the two.

### New

- `pywapor.Project(folder, bb, period)` with `load_plan`, `set_passwords`,
  `live`, `run`, `open` and `upgrade`.
- `pywapor.Plan`: `from_name`, `from_recipes`, `from_json`, `add_recipe`,
  `remove_recipe`, `to_json`; on a project also `slots` and `remove(slot)`.
- `pywapor.plans()`, `pywapor.recipes()`, `pywapor.browse(folder)`.
- `pywapor.collect`: lazy-dino's data sources. `pywapor.models`: surflux's
  `etlook`, `se_root`, `quality` and `cfix`.
- Recipes are data with numbered revisions that never change. A project
  folder pins the revision of each recipe it uses, in `pywapor.json`.
- Daily values with `project.open(layer, daily=True)`.

### Recipe revisions

| Recipe | Revision | Layers |
|---|---|---|
| `L3-RSM-D` | 1 | `L3-RSM-D` |
| `L3-AETI-D` | 1 | `L3-E-D`, `L3-T-D`, `L3-I-D`, `L3-AETI-D` |
| `L3-NPP-D` | 1 | `L3-NPP-D` |
| `L3-QUAL-NDVI-D` | 1 | `L3-QUAL-NDVI-D` |

### Not in this version

WaPOR 2, near-real-time plans, summaries, side-loading of own data, polygon
extents, reference evapotranspiration as a layer, levels 1 and 2, netCDF
output.
