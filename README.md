# pyWaPOR

[![downloads](https://img.shields.io/pypi/dw/pywapor)](https://pypistats.org/packages/pywapor) [![version](https://img.shields.io/pypi/v/pywapor)](https://pypi.org/project/pywapor/) [![conda downloads](https://img.shields.io/conda/dn/conda-forge/pywapor?label=conda%20downloads)](https://anaconda.org/conda-forge/pywapor) [![conda version](https://img.shields.io/conda/vn/conda-forge/pywapor)](https://anaconda.org/conda-forge/pywapor)

This repository contains a Python implementation of the algorithm used to generate the [WaPOR](http://www.fao.org/in-action/remote-sensing-for-water-productivity/en/) [datasets](https://wapor.apps.fao.org/home/WAPOR_2/1). It can be used to calculate evaporation, transpiration and biomass production maps.

<p align="center"><b><a href="https://www.fao.org/aquastat/py-wapor/">Documentation</a></b></p>

## Installation

pyWaPOR works on Windows, macOS and Linux, and needs Python 3.12 or later. Choose one of these three ways to install it.

Version 4 is a new package under the old name: scripts written for version 3 do not work with it. To stay on version 3, use `pip install "pywapor<4"`.

### With conda

The easiest way. It also installs [GDAL](https://gdal.org), which pyWaPOR uses to read the satellite and weather files.

```bash
conda create -n pywapor -c conda-forge "pywapor>=4"
conda activate pywapor
```

### With pip

pip cannot install GDAL. So let conda install GDAL and its dependencies, then use pip.

```bash
conda create -n pywapor -c conda-forge python=3.13 gdal libgdal-jp2openjpeg libgdal-netcdf libgdal-hdf5 h5py rasterio pyresample pykdtree
conda activate pywapor
pip install pywapor
```

### On Google Colab

GDAL is already installed there, so pip is enough.

```python
%pip install pywapor
```

pip may end with an error about conflicts with `google-colab` or `datasets`. pyWaPOR is installed all the same. Restart the runtime if Colab asks for it.

## Example

Make WaPOR's level 3 layers (20 m) for 2025, for an area in Awash, Ethiopia:

```python
import pywapor

folder = "my_project"                    # downloads and results are kept here
bb = [39.1, 8.2, 39.5, 8.6]              # west, south, east, north
period = ["2025-01-01", "2025-12-31"]    # first and last day

project = pywapor.Project(folder, bb, period, options={"memory_limit_gb": 10})
project.load_recipe_set("WaPOR3-L3-D")
print(project)

project.set_passwords()                  # asks for the logins that are missing
project.live()                           # a page that follows the run; its address is printed
project.run()

print(project.open("L3-AETI-D"))         # an xarray.Dataset, a value a dekad
```

The first run of a new area takes long, because it downloads all the input data. For a first try, choose a smaller area and a shorter period. A run that stops goes on where it was when you start it again.

## Contact

For technical questions or bug reports, please open an [issue here](https://github.com/un-fao/fao-wetl-pywapor/issues). For more general questions, please contact Bert Coerver at [bert.coerver@fao.org](mailto:bert.coerver@fao.org) or the WaPOR team at [wapor@fao.org](mailto:wapor@fao.org).

## WaPOR documentation

**WaPOR v3**

- [WaPOR-ETLook Online Manual (v3)](https://github.com/un-fao/wapor-et-look/wiki)

**WaPOR v2**

- [WaPOR-ETLook Data Manual (v2)](https://storage.googleapis.com/fao-cog-data/WAPOR_DOCS/FRAME_ET_v2_data_manual_finaldraft_v2.2.pdf)
- [WaPOR-Biomass Data Manual (v2)](https://storage.googleapis.com/fao-cog-data/WAPOR_DOCS/FRAME_NPP_v2_data_manual_finaldraft_v2.2.pdf)

**WaPOR v1**

- [WaPOR-ETLook Data Manual (v1)](https://storage.googleapis.com/fao-cog-data/WAPOR_DOCS/20190522_V1_WaPOR_v_1_Data_Manual_Evapotranspiration.pdf)

## Acknowledgments

The methodology for WaPOR was developed by the FRAME1 consortium, consisting of eLEAF (lead), VITO, ITC, University of Twente and Waterwatch foundation, commissioned by and in partnership with the Land and Water Division of FAO. The method for calculating evapotranspiration is based on the ETLook model developed by eLEAF in 2010. The method for calculating total biomass production is based on the C-Fix model.

The core physical functions in `pywapor.models.etlook` and `pywapor.models.cfix` are based on code written by Henk Pelgrum (eLEAF) and Rutger Kassies (eLEAF). The other parts of pyWaPOR have been developed by Bert Coerver (FAO), Tim Hessels (WaterSat), and, in the framework of the ESA-funded ET4FAO project, Radoslaw Guzinski (DHI-GRAS), Hector Nieto (Complutig) and Laust Faerch (DHI-GRAS).
