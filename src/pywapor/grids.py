"""From a bounding box to the extent and grid a recipe's plans are made on.

A recipe says which grid its layers are on (its ``grid``); this module turns
that and a project's box into what ``cubit.plan`` takes as ``extent`` and
``options``.

``{"kind": "utm"}``
    Level 3: the first variable's own grid (Sentinel-2's 20 m) in the UTM
    zone of the box's centre. Sentinel-2's tiles of two zones overlap, and
    cubit reads the one named here (``reference_crs``).
``{"kind": "wapor_tile", "layer": "L1-UTM-RSM-D"}``
    WaPOR's own grid of that layer (no recipe of 4.0.0 is made on it; one of
    your own can be): the tile of WaPOR's UTM grid the box is in, cut down to
    the box; on an overlap of tiles the one WaPOR's lon/lat layer shows. A
    box that no single tile holds is not taken yet. The tiles are asked of
    WaPOR's catalogue, so this needs the network.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def check_bb(bb: Any) -> list[float]:
    """``[xmin, ymin, xmax, ymax]`` in degrees, as pywapor 3 took it."""
    if isinstance(bb, (str, bytes, Mapping)) or hasattr(bb, "geom_type") or hasattr(bb, "__geo_interface__"):
        raise NotImplementedError(
            "a polygon extent is not supported yet: give a bounding box "
            "[xmin, ymin, xmax, ymax] in degrees"
        )
    try:
        box = [float(v) for v in bb]
    except TypeError:
        raise NotImplementedError(
            "a polygon extent is not supported yet: give a bounding box "
            "[xmin, ymin, xmax, ymax] in degrees"
        ) from None
    if len(box) != 4:
        raise ValueError(f"bb must be [xmin, ymin, xmax, ymax], got {len(box)} values")
    xmin, ymin, xmax, ymax = box
    if not (-180 <= xmin < xmax <= 180):
        raise ValueError(f"bb: xmin {xmin} must be west of xmax {xmax}, both within -180 to 180")
    if not (-90 <= ymin < ymax <= 90):
        raise ValueError(f"bb: ymin {ymin} must be south of ymax {ymax}, both within -90 to 90")
    return box


def area_of(bb: Sequence[float]) -> dict:
    """The box as cubit's ``{"x_range": ..., "y_range": ...}``."""
    xmin, ymin, xmax, ymax = bb
    return {"x_range": (xmin, xmax), "y_range": (ymin, ymax)}


def utm_crs(bb: Sequence[float]) -> str:
    """The UTM zone of the box's centre, as ``EPSG:326zz`` or ``EPSG:327zz``."""
    xmin, ymin, xmax, ymax = bb
    lon, lat = (xmin + xmax) / 2, (ymin + ymax) / 2
    zone = min(int((lon + 180) // 6) + 1, 60)
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def bind(grid: Mapping, bb: Sequence[float]) -> tuple[Any, dict]:
    """``(extent, options)`` for ``cubit.plan``, for a recipe's ``grid`` over ``bb``."""
    kind = grid.get("kind")
    if kind == "utm":
        return area_of(bb), {"reference_crs": utm_crs(bb)}
    if kind == "wapor_tile":
        import shapely

        from cubit.external.wapor import tiles_of

        # Asks WaPOR's catalogue for the grid's tiles: the network, once a grid a process.
        tiles = tiles_of(grid["layer"], area_of(bb))
        box = shapely.box(bb[0], bb[1], bb[2], bb[3])
        whole = [tile for tile in tiles if tile.wgs84_extent.contains(box)]
        if not whole:
            raise NotImplementedError(
                f"the box {list(bb)} is in none of the tiles of WaPOR's grid of {grid['layer']} "
                f"entirely (it reaches {', '.join(t.code for t in tiles)}): one tile a project "
                f"for now, so make the box fit one"
            )
        # Tiles overlap; where they do, the last is the one WaPOR's own lon/lat layer shows.
        return whole[-1], {}
    raise ValueError(f"unknown grid kind {kind!r}")


def inside(bb: Sequence[float], box: Mapping) -> bool:
    """Whether the whole of ``bb`` is inside ``{"x_range": ..., "y_range": ...}``."""
    xmin, ymin, xmax, ymax = bb
    (x0, x1), (y0, y1) = box["x_range"], box["y_range"]
    return x0 <= xmin and xmax <= x1 and y0 <= ymin and ymax <= y1
