"""PROJ's database, found again when the environment points to another one's.

conda sets ``PROJ_DATA`` when an environment is activated. A Python started
without that, as a notebook's often is, inherits the variable from whatever
started it, and PROJ refuses a database older than itself: no CRS can be looked
up, and the stores in a project folder are not found again. :func:`repair` sets
that right for this process, and leaves a PROJ that works alone.
"""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger(__name__)


def _own() -> str | None:
    """The folder of the database that this Python's conda environment has, if it is one."""
    for parts in (("share", "proj"), ("Library", "share", "proj")):         # the second on Windows
        folder = os.path.join(sys.prefix, *parts)
        if os.path.isfile(os.path.join(folder, "proj.db")):
            return folder
    return None


def _wheel(library: str) -> str | None:
    """The database that came in ``library``'s own wheel; none when conda installed it."""
    if library == "rasterio":
        from rasterio.env import PROJDataFinder

        return PROJDataFinder().search_wheel()
    import pyproj

    folder = os.path.join(os.path.dirname(pyproj.__file__), "proj_dir", "share", "proj")
    return folder if os.path.isdir(folder) else None


def _point_to(folder: str | None) -> None:
    """Have pyproj, GDAL and rasterio read the database in ``folder``; one from a wheel, its own."""
    import pyproj
    import rasterio.env

    from osgeo import osr

    if _wheel("pyproj") or folder:
        pyproj.datadir.set_data_dir(_wheel("pyproj") or folder)
    # GDAL before rasterio: from conda they share a library, and from a wheel rasterio has its own.
    osr.SetPROJSearchPaths([folder] if folder else [])
    theirs = _wheel("rasterio") or folder or rasterio.env.PROJDataFinder().search()
    if theirs:
        rasterio.env.set_proj_data_search_path(theirs)


def repair() -> None:
    """Make PROJ work in this process if it does not, with a warning; :class:`cubit.proj.ProjError` if it cannot be."""
    from cubit import proj

    failed = proj.failures()
    if not failed:
        return
    was = {name: os.environ[name] for name in proj.VARIABLES if os.environ.get(name)}
    problem = proj.message(failed)                         # as the environment is now
    folder = _own()
    # The variables too: what this process starts reads them, and so does what it imports later.
    for name in proj.VARIABLES:
        os.environ.pop(name, None)
    if folder is not None and not _wheel("rasterio"):      # the variable goes before a wheel's own
        os.environ["PROJ_DATA"] = folder
    try:
        _point_to(folder)
        left = proj.failures()
    except Exception as exc:
        log.debug("PROJ could not be pointed to %s", folder, exc_info=True)
        left = {"the repair": f"{type(exc).__name__}: {exc}"}
    if left:
        os.environ.pop("PROJ_DATA", None)
        os.environ.update(was)
        raise proj.ProjError(problem)
    log.warning(
        "%s: PROJ cannot read the database there, so this session uses %s instead. "
        "Activate the environment this Python is of before starting it, and this goes away.",
        " and ".join(f"{name}={value}" for name, value in was.items()) or "PROJ found no database",
        folder or "the one each library came with",
    )
