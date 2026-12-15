# Features per version

Which features pywapor has in each version, to keep track of parity between
3 and 4. Status of 14 December 2026.

The column for 3 is the released package (3.7.6). The column for 4.0.0 is
this repository, which is not released yet.

| Word | Meaning |
|---|---|
| yes | in the package: part of its API, or used by a recipe it ships |
| library | lazy-dino, cubit, surflux or an xr package has it and pywapor installs it, but no shipped recipe uses it. Reachable through a recipe of your own (`Plan.from_json`) or the library itself |
| no | not available |
| dropped | left out of 4.0.0 on purpose |

Update a row when its status changes, and add a column for each release
that moves one.

How far "yes" has been checked for 4.0.0: every recipe plans offline over
its example area and each of its steps is tested against the script it came
from. The level 3 plan has been run from download to layer and gives the
numbers of the scripts it came from.

## Workflow and API

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| `pywapor.Project(folder, bb, period)` | yes | yes | same call; 4 widens the period to whole dekads and says so |
| What to make, by name | yes | yes | 3: `load_configuration(name=...)`; 4: `load_plan(name="WaPOR-L3")`, a plan of recipes |
| What to make, from and to a JSON file | yes | yes | `Plan.from_json`, `Plan.to_json`; a JSON written by 3 cannot be read |
| What to make, from a summary (`summary=`, `Configuration.summary`) | yes | dropped | may come back later |
| Pick layers instead of a whole level | no | yes | `Plan.from_recipes(["L3-T-D"])`, `add_recipe`, `remove_recipe` |
| `set_passwords()` | yes | yes | asks only for the logins the loaded plan needs |
| `download_data()`, `run_pre_se_root()`, `run_se_root()`, `run_pre_et_look()`, `run_et_look()` | yes | no | one `project.run()`; `project.run("L3-RSM-D")` builds one layer and what it needs |
| Leave a step out of a run | no | yes | `project.plan.remove(slot)` takes a slot and everything made from it |
| Open a layer | yes | yes | 3: the dataset a run returns; 4: `project.open("L3-T-D")`, lazy, at any time after a run |
| Daily values besides the dekads | yes | yes | `project.open(layer, daily=True)`, for soil moisture, E, T and I |
| Change a parameter | yes | yes | 3: edit the input dataset between the steps; 4: `params=`, which makes a custom recipe with stores of its own |
| Change an input between the pre step and the model | yes | no | no side-loading in 4.0.0 |
| Choose outputs (`export_vars`: default, all, a list) | yes | library | the recipe lists its outputs; surflux `outputs=` in a recipe of your own |
| Models without a project | yes | yes | 3: `pywapor.et_look.main`; 4: `pywapor.models.etlook.model().apply_to(ds)` |
| Data without a project | yes | yes | 3: `pywapor.collect.product.<SOURCE>.download(...)`; 4: `pywapor.collect.<SOURCE>(...).dataset`, lazy, another call signature |
| Recipes with numbered revisions, pinned per project folder | no | yes | `<folder>/pywapor.json`; `project.upgrade()` moves the pins |
| Provenance on a layer | no | yes | recipe, revision, hash and parameters as attributes of what `open` returns; the runs in `pywapor.json` |
| Page that follows a run | no | yes | `project.live()` |
| Browser of a folder's stores and runs | no | yes | `pywapor.browse(folder)` |
| Plots and comparison statistics (`post_et_look`) | yes | no | |

## Plans and layers

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| WaPOR 3, level 1 (300 m) | no | no | no recipe yet; its sources are in the libraries |
| WaPOR 3, level 2 (100 m) | yes | no | no recipe yet. 3 made all outputs, on Sentinel-2's 60 m grid |
| WaPOR 3, level 3 (20 m) | yes | yes | `WaPOR-L3`: soil moisture, E, T, I, AETI, net primary production, NDVI quality |
| WaPOR 2, levels 1 to 3 | yes | no | |
| `nrt` (GEOS-5 weather) | yes | no | GEOS-5 is a source; there is no near-real-time recipe |
| `all_in` (Landsat and Sentinel-2 together) | yes | no | |
| Evaporation, transpiration, interception, AETI | yes | yes | the recipe `L3-AETI-D` writes `L3-E-D`, `L3-T-D`, `L3-I-D` and `L3-AETI-D` |
| Relative root zone soil moisture | yes | yes | `L3-RSM-D` |
| Net primary production | yes | yes | `L3-NPP-D` |
| Reference evapotranspiration | yes | library | an ETLook output; no recipe |
| Quality layer: dekads since the last valid NDVI | no | yes | `L3-QUAL-NDVI-D` |
| Quality layer: days since the last valid temperature | no | library | `pywapor.models.quality`; no recipe |
| NDVI as a layer | no | no | |
| Dekads as WaPOR stores them (mean of the days, cut-off, step) | no | yes | |
| The WaPOR database itself, to compare with | no | yes | `pywapor.collect.WAPOR3` |

## Data sources

| Source | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| Sentinel-2 L2A, 20 m | yes | yes | 3: Copernicus Data Space; 4: the AWS archive, Data Space as library |
| Sentinel-2 L2A, 10 m | yes | library | |
| Sentinel-2 L2A, 60 m | yes | no | |
| VIIRS I-bands, Suomi NPP | yes | yes | |
| VIIRS I-bands, NOAA-20 and NOAA-21 | no | library | |
| MODIS Terra swath reflectance (MOD09) | no | library | |
| MODIS tiles (MOD13Q1, MYD13Q1, MOD11A1, MYD11A1, MCD43A3) | yes | no | |
| Landsat 5, 7, 8, 9 (surface reflectance and temperature) | yes | no | |
| PROBA-V (Terrascope) | yes | no | |
| Sentinel-3 SLSTR land surface temperature | yes | no | |
| ERA5 hourly, single levels | yes | yes | from the CDS (ordered) and from the ARCO store |
| AgERA5 | yes | yes | daily wind; the other statistics as library |
| GEOS-5 FP | yes | yes | |
| MERRA-2 | yes | no | |
| MSG radiation (LSA SAF) | yes | yes | the daily flux, where the 0 degree disc sees; GEOS-5 elsewhere |
| CHIRPS | yes | library | the recipes take IMERG |
| IMERG Late | no | yes | |
| Copernicus DEM GLO-30, GLO-90 | yes | yes | |
| SRTM 30 m | yes | no | |
| GLOBCOVER 2009 | yes | no | |
| ESA WorldCover 10 m | no | yes | land cover parameters by the WaPOR wiki's table |
| WaPOR 3 static maps (FAO's `PYWAPOR-L*V3`) | yes | yes | |
| WaPOR 2 static maps | yes | no | |
| Own files, static | yes | library | cubit's file product, in a recipe of your own |
| Own files with a time axis | yes | no | 3: `FILE:` in a summary |
| Output of another run as input | yes | yes | 3: `FILE:...se_root_out*.nc`; 4: a recipe reads another recipe's layer |

## Preparing the inputs

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| All variables on one grid | yes | yes | 3: `_EXAMPLE_`; 4: the recipe's grid (Sentinel-2's at level 3) |
| Resampling: bilinear, nearest | yes | yes | |
| Resampling: mode, average and GDAL's other kernels | no | yes | |
| Swath data onto a grid | yes | yes | |
| Sentinel-2 cloud mask from the scene classification | yes | library | |
| Sentinel-2 cloud mask by KappaMask | no | yes | |
| VIIRS cloud mask | yes | yes | with the distance to cloud as a weight |
| Thermal sharpening | yes | yes | 3: pyDMS; 4: cubit's `dms` on xr-dms, with terrain and a bare soil index |
| Linear interpolation in time | yes | yes | |
| Whittaker smoothing | yes | yes | plus weights, an upper envelope and a look-ahead |
| Spatial gap filling by nearest valid pixel (`gap_fill`) | yes | no | |
| Weiss gap filling | no | yes | level 3 |
| Composites: mean per day | yes | yes | min and max as library |
| Composites per dekad | yes | yes | |
| Composites over any number of days (`bin_length`) | yes | no | daily and dekadal only |
| Lapse rate correction of temperature | yes | yes | |
| Slope and aspect from the elevation | yes | no | |
| Radiation corrected for terrain | yes | library | cubit's `shortwave_terrain` |
| Brightness temperature to land surface temperature | yes | yes | 3: emissivity from NDVI; 4: single-channel formula in surflux |
| Spectral indices from Sentinel-2 (NDVI, MNDWI, PSRI, BSI, NMDI, red edge) | yes | yes | as the sharpening's features |
| Albedo from Sentinel-2 bands | yes | yes | the wiki's weights |
| Albedo from Landsat or MODIS | yes | no | |
| Land cover to model parameters (stomatal resistance, obstacle height, land mask) | yes | yes | 3: WaPOR and GLOBCOVER classes; 4: WorldCover |
| Own function on one variable (`_ENHANCE_`, enhancers) | yes | no | |
| Own function on the whole dataset | yes | library | cubit's `Plan.derive`, on `project.plan.cubit` |
| Per-pixel quality flag and distance to the nearest observation | no | yes | level 3: `open` returns them beside the layer |

## Models

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| SE_ROOT version 3 | yes | yes | |
| SE_ROOT version 2 | yes | library | |
| ET_LOOK version 2 | yes | yes | the level 3 recipe runs `v2` with production's parameters |
| ET_LOOK version 3 | yes | library | |
| Biomass (C-Fix) | yes | library | |
| Every intermediate variable as output | yes | library | |
| Quality counts | no | yes | |
| Every parameter and its value written in the recipe | no | yes | defaults included, so a changed default cannot move a revision |

## Running

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| Bounding box extent | yes | yes | |
| Polygon extent | no | no | raises `NotImplementedError` |
| Reuse of what was downloaded or computed before | yes | yes | 3: files by name in the project folder; 4: stores addressed by their content, shared between projects in one folder |
| Retry after a server error | yes | yes | |
| Logins checked | yes | yes | 3: when entered in `set_passwords()`; 4: at the start of every run too |
| Project folder checks and cleaning | yes | no | not needed: a store built for another extent or period has another address |
| Memory limit | no | yes | `Project(..., options={"memory_limit_gb": 8})`; 3 took a chunk size |
| Log of what ran | yes | yes | 3: a log file; 4: a run record per run, a key file per store, the history in `pywapor.json` |
| Notice of a newer version at start | yes | no | |
| Switch off SSL verification (`PYWAPOR_VERIFY_SSL`) | yes | no | |
| Keep temporary files (`PYWAPOR_REMOVE_TEMP_FILES`) | yes | no | |
| Output as netCDF | yes | no | 4 writes zarr stores |
| pywapor's short variable names (`ndvi`, `se_root`, `t_24_mm`) | yes | library | 4 uses CF-style names; `pywapor.models.names.PYWAPOR` maps them |

## Installing and documentation

| Feature | 3.7.6 | 4.0.0 | Note |
|---|---|---|---|
| Python | 3.12 and up | 3.13 and up | |
| `pip install` | yes | no | not released yet |
| conda-forge | yes | no | planned for pywapor itself, after the pip release |
| Windows | yes | not checked | |
| Documentation site | yes | no | |
| Example scripts | yes | yes | 3: notebooks (introduction, passwords, side-loading, enhancers); 4: `examples/wapor_l3.py` |
