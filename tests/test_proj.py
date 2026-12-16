"""PROJ's database: another environment's is replaced by our own, one that works is left alone."""

import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from pywapor import proj

from .conftest import BOX, PERIOD

SCRIPT = """
import os, sys, threading, warnings
warnings.simplefilter("ignore")
import rasterio, pyproj                  # before pywapor: they have read the variable by then
import pywapor
from rasterio.crs import CRS
if sys.argv[2] == "nothing to go to":
    from pywapor import proj
    proj._own = lambda: None
project = pywapor.Project(sys.argv[1], %r, %r, options={"progress": False})
try:
    plan = project.load_recipe_set("WaPOR3-L3-D")
except Exception as error:
    print("ERROR", type(error).__name__, error)
else:
    print("CRS", str(CRS.from_wkt(open(sys.argv[3]).read())))
    told = []
    look = threading.Thread(target=lambda: told.append(pyproj.CRS.from_epsg(32737).to_epsg()))
    look.start(); look.join()
    print("THREAD", told)
print("PROJ_DATA", os.environ.get("PROJ_DATA"))
""" % (BOX, PERIOD)


@pytest.fixture
def older_database(tmp_path):
    """A folder with the PROJ database of an older environment, which PROJ here refuses."""
    own = proj._own()
    if own is None:
        pytest.skip("PROJ's database is not conda's here")
    folder = tmp_path / "proj"
    folder.mkdir()
    shutil.copyfile(os.path.join(own, "proj.db"), folder / "proj.db")
    with sqlite3.connect(folder / "proj.db") as db:
        db.execute("UPDATE metadata SET value = '0' WHERE key = 'DATABASE.LAYOUT.VERSION.MINOR'")
    db.close()
    return folder


def started_with(proj_data, tmp_path, how="as it is"):
    """What the script says in a Python of its own, started with ``PROJ_DATA``."""
    from rasterio.crs import CRS

    (tmp_path / "utm.wkt").write_text(CRS.from_epsg(32737).to_wkt())
    env = {k: v for k, v in os.environ.items() if k != "PROJ_LIB"} | {"PROJ_DATA": str(proj_data)}
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path / "folder"), how, str(tmp_path / "utm.wkt")],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    said = {line.partition(" ")[0]: line.partition(" ")[2] for line in done.stdout.splitlines()}
    return said, done.stderr


def test_the_database_of_another_environment_is_replaced(older_database, tmp_path):
    said, err = started_with(older_database, tmp_path)
    assert said["CRS"] == "EPSG:32737" and said["THREAD"] == "[32737]"
    assert said["PROJ_DATA"] == proj._own()                  # for what this process starts
    assert f"PROJ_DATA={older_database}" in err and "Activate the environment" in err


def test_without_one_to_go_to_it_says_what_to_do(older_database, tmp_path):
    said, _ = started_with(older_database, tmp_path, "nothing to go to")
    assert said["ERROR"].startswith("ProjError") and f"PROJ_DATA={older_database}" in said["ERROR"]
    assert said["PROJ_DATA"] == str(older_database)          # left as it was


def test_one_that_works_is_left_alone(tmp_path):
    said, err = started_with(proj._own() or os.environ.get("PROJ_DATA", ""), tmp_path)
    assert said["CRS"] == "EPSG:32737" and "cannot read" not in err
