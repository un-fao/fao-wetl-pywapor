# pywapor

pywapor makes the layers of FAO's WaPOR database for an area and a period of
your choice: soil moisture, evaporation, transpiration, interception, net
primary production and NDVI quality, from open satellite and weather data.

It comes with *recipes*, one for each model (SE_root, ETLook, C-Fix). A recipe
says which data is read, how it is brought onto one grid and time axis, and how
the model is run on it, with every parameter.

The [documentation](https://storage.googleapis.com/fao-aquastat-port-site-review/aquastat/py-wapor/index.html)
has the API and the examples. Code written for version 3 does not run on
version 4.

## Installation

pywapor needs Python 3.12 or later. It is installed in two steps, the same on
Windows, Linux and macOS: [GDAL](https://gdal.org) and what is built on it with
conda, then pywapor with pip.

```bash
conda create -n pywapor -c conda-forge python=3.13 gdal libgdal-jp2openjpeg libgdal-netcdf libgdal-hdf5 h5py rasterio pyresample pykdtree
conda activate pywapor
pip install pywapor
```

pip alone is not enough: PyPI has no ready-made GDAL. The three `libgdal-`
packages let GDAL read the satellite and weather files (JPEG 2000, netCDF and
HDF5), which conda's `gdal` does not do by itself. `h5py` is in the list because
on Windows pip's version keeps GDAL from reading netCDF.

Activate the environment before you start Python, a notebook too. Without that,
`PROJ_DATA` can point to the map projections of another environment. pywapor then
uses those of its own environment, and warns.

The first project of a session looks on PyPI for a newer pywapor, and warns when
there is one. Set the environment variable `PYWAPOR_NO_UPDATE_CHECK=1` to turn
that off.

### Google Colab

Colab has GDAL already, so there pip is enough:

```python
%pip install "pywapor @ git+https://github.com/un-fao/fao-wetl-pywapor.git@dev"
```

pip may end with an error about dependency conflicts with `google-colab`
(pandas) and `datasets` (fsspec). pywapor is installed all the same, and does not
use either package. Restart the runtime if Colab asks for it.

`project.set_passwords()` asks for the logins in the notebook, but they are lost
when Colab deletes the runtime. To keep them, save them as Colab secrets: click
the key icon in the left sidebar, add the names below with their values, and turn
on *Notebook access* for each. Secrets belong to your Google account and are not
shared with the notebook.

| Secret | Where to get it |
|---|---|
| `ECMWF_DATASTORES_KEY` | the personal access token on your [Climate Data Store profile](https://cds.climate.copernicus.eu/profile). Also accept the licences of [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=download) and [AgERA5](https://cds.climate.copernicus.eu/datasets/sis-agrometeorological-indicators?tab=download), at the bottom of each page |
| `CDSE_S3_ACCESS_KEY`, `CDSE_S3_SECRET_KEY` | the [Copernicus Data Space key manager](https://eodata-s3keysmanager.dataspace.copernicus.eu/). The account also needs [access to the Copernicus DEM](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/ccm-how-to-register) |
| `LAADS_TOKEN` | *Generate Token* on your [NASA Earthdata profile](https://urs.earthdata.nasa.gov/). Also approve *NASA GESDISC DATA ARCHIVE* there, under *Applications* |
| `LSASAF_USERNAME`, `LSASAF_PASSWORD` | your [LSA SAF](https://lsa-saf.eumetsat.int) account |

Then run this in every new session, before `project.run()`:

```python
import os
from google.colab import userdata

for name in ["ECMWF_DATASTORES_KEY", "CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY",
             "LAADS_TOKEN", "LSASAF_USERNAME", "LSASAF_PASSWORD"]:
    os.environ[name] = userdata.get(name)
```

The Earthdata token (60 days) and the Copernicus Data Space keys expire: replace
the secret when they do. The project folder is deleted with the runtime too, so
copy what you want to keep to Google Drive or download it.

## A first run

```python
import pywapor

bb = [37.30, -0.76, 37.38, -0.68]        # west, south, east, north
period = ["2025-01-01", "2025-01-10"]

project = pywapor.Project("my_project", bb, period)
project.load_recipe_set("WaPOR3-L3-D")
project.run()

transpiration = project.open("L3-T-D")   # an xarray.Dataset
```

`run` asks for the logins it needs and does not have yet. The first run of a
new area takes long: the soil moisture is smoothed over time, so it also
downloads the thermal images of the 60 days before the period and the 70 days
after it. A run that stops goes on where it was, and a second period in the
same folder reuses what overlaps.

For those 70 days a recent period cannot be run yet. `run` looks this up before
it downloads anything: if a source has no data for part of what is read, it stops
with the dates of each such source and the periods that can be run.

Every run writes a log file in the project folder, `my_project/logs`, with its
steps, its warnings and every error in full. Send that file along when you report
a problem. Your logins are masked in it, but do look it over before you post it
in public: it has the area, the period and the folder names.

`examples/wapor_l3.py` is a fuller script, with a limit on the memory, a page
that follows the run, and daily values.

## Models, recipes and layers

![A project (a folder, an area and a period) plus a recipe set (WaPOR3-L3-D and its four recipes) is a plan; each recipe in the plan makes one or more layers.](https://raw.githubusercontent.com/un-fao/fao-wetl-pywapor/main/docs/images/vocabulary.png)

| Word | Meaning |
|---|---|
| layer | an output, by its WaPOR code: `L3-T-D` |
| recipe | a model run on chosen data, and the layers that makes. `L3-etlook` runs ETLook at level 3 and makes `L3-E-D`, `L3-T-D`, `L3-I-D` and `L3-AETI-D` |
| revision | a recipe's number, `L3-etlook@1`. A revision never changes once released |
| recipe set | a group of recipes, without an area or period: `WaPOR3-L3-D` |
| plan | what a project builds: a recipe set over the project's box and period |
| project folder | where the stores are. Several projects can share one |

A recipe is named after its level and its model, as `pywapor.models` has it.
4.0.0 has these, together the recipe set `WaPOR3-L3-D` (20 m):

| Recipe | Model | Layers |
|---|---|---|
| `L3-se_root` | SE_root | `L3-RSM-D` |
| `L3-etlook` | ETLook | `L3-E-D`, `L3-T-D`, `L3-I-D`, `L3-AETI-D` |
| `L3-cfix` | C-Fix | `L3-NPP-D` |
| `L3-ndvi_quality` | NDVI quality | `L3-QUAL-NDVI-D` |

A fifth recipe, `WaPOR3-L3-D-reference`, is in no set. It runs no model: it downloads the
same layers as FAO publishes them, for the project's box and period, where WaPOR
has a level 3 area. Their names end in `-reference`:

```python
project.load_recipe_set("WaPOR3-L3-D")
project.add_recipe("WaPOR3-L3-D-reference")
project.run()

own, wapor = project.open("L3-T-D"), project.open("L3-T-D-reference")
```

They stay on WaPOR's grid, which is in the northern UTM zone everywhere. South of
the equator, add 10 000 000 to their `y` to lay them on your own.

`project.remove_recipe("L3-ndvi_quality")` takes a recipe out of the plan, and every
recipe that reads it.

```python
pywapor.recipe_sets()                             # WaPOR3-L3-D and its recipes
pywapor.recipes()                                 # model, revisions, layers, sources and logins of each recipe

recipes = pywapor.RecipeSet.from_name("WaPOR3-L3-D")
recipes = pywapor.RecipeSet.from_layers(["L3-T-D"])        # the recipe that makes it, and what that reads
recipes = pywapor.RecipeSet.from_recipes(["L3-etlook"])    # the same, by the recipe's name
recipes.add_recipe("L3-ndvi_quality")
recipes.remove_recipe("L3-etlook")                # and every recipe that reads it
recipes.to_json("my_recipes.json")                # pywapor.RecipeSet.from_json reads it back

project.load_recipe_set(recipes)
project.plan                                      # printed: what is on disk and what a run builds
project.plan.slots                                # every store of the plan, by name
project.plan.remove_slot("L3-se_root/overpasses/raw:viirs.snpp")   # that slot and all that is made from it
project.run("L3-RSM-D")                           # one layer and what it needs
```

Level 3 is made on Sentinel-2's grid, anywhere. The extent is a bounding box.
Levels 1 and 2 have no recipes yet.

## Changing a parameter

Every parameter of a recipe is written in the recipe, its model's defaults
included. To change one:

```python
full_cover = "normalized_difference_vegetation_index_at_full_vegetation"
recipes = pywapor.RecipeSet.from_recipes(["L3-se_root"], params={"L3-se_root": {full_cover: 0.9}})
recipes.recipes     # {'L3-se_root': '1+custom.<hash>'}
```

That is a custom recipe. A name the recipe's model does not take is refused, with
the names it does take. Its layers get stores of their own, next to those
of the released revision, and share its downloads. Removing a recipe or a
slot does not make a recipe custom: what is left has the same values.

## The same numbers later

- A released revision is a file that is never edited, and a test checks its
  hash. A change to a recipe is a new revision.
- A project folder remembers the revision of each recipe it first used
  (`pywapor.json`). A later pywapor keeps building those revisions in that
  folder until you call `project.upgrade_recipes()`.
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
