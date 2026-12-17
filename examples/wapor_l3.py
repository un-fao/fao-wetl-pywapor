"""WaPOR's level 3 layers over a box: soil moisture, evaporation, transpiration, interception, their sum and
net primary production.

One recipe set, `WaPOR3-L3-D`: the recipes `L3-se_root`, `L3-etlook`, `L3-cfix` and `L3-ndvi_quality`, each at the revision
the folder has used before, or its latest. The first run downloads: Sentinel-2 and VIIRS for five months around the period (the
smoothers read 60 days before it and 70 after), ERA5 and AgERA5 from the Climate Data Store (ordered first, queued
there for minutes to hours), IMERG, LSA SAF's radiation and GEOS-5. A run that stops goes on where it was.

Needs logins for the Climate Data Store, the Copernicus Data Space, Earthdata and LSA SAF: `set_passwords` asks for
the ones that are missing.
"""

import pywapor

FOLDER = "pywapor_data"                     # the project folder: stores, and the revisions it was made with
BB = [37.30, -0.76, 37.38, -0.68]           # xmin, ymin, xmax, ymax: 9 km inside WaPOR's level 3 area at Mwea, Kenya
PERIOD = ["2025-01-01", "2025-01-10"]       # first and last day, widened to whole dekads
MEMORY_LIMIT_GB = 8                         # each slot is built on as many threads as keep it under this

project = pywapor.Project(FOLDER, BB, PERIOD, options={"memory_limit_gb": MEMORY_LIMIT_GB})
project.load_recipe_set("WaPOR3-L3-D")
print(project)

project.set_passwords()
view = project.live()                       # a page that follows the run; its address is printed
result = project.run()
print(result)

transpiration = project.open("L3-T-D")                  # a value a dekad, lazy
daily = project.open("L3-T-D", daily=True)              # the days it is the mean of
print(transpiration)
