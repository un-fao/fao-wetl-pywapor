"""Fixtures: a project over a small box at Mwea, a second revision of the recipes, a cube of made-up values."""

import copy
import json

import numpy as np
import pytest

import pywapor

from pywapor import recipe

BOX = [37.30, -0.75, 37.34, -0.71]          # inside WaPOR's level 3 area at Mwea, Kenya
PERIOD = ["2025-01-01", "2025-01-20"]
OPTIONS = {"progress": False}


@pytest.fixture(autouse=True)
def no_update_check(monkeypatch):
    """No test asks PyPI for a newer pywapor."""
    monkeypatch.setenv("PYWAPOR_NO_UPDATE_CHECK", "1")


@pytest.fixture(autouse=True)
def no_date_lookups(monkeypatch):
    """No test asks a source which dates it has: none has bounds, unless a test says so."""
    from cubit import coverage

    monkeypatch.setattr(coverage, "_ANSWERS", {})
    monkeypatch.setattr(coverage, "_ask", lambda cls, variable: None)


@pytest.fixture(autouse=True)
def no_real_orders(monkeypatch):
    """No test orders from the Climate Data Store, with the login of whoever runs it."""
    from lazy_dino.cds import OrderSet

    def submit(self):
        raise RuntimeError("a test tried to order from the Climate Data Store")

    monkeypatch.setattr(OrderSet, "submit", submit)
    monkeypatch.setattr(OrderSet, "poll", submit)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "folder"


@pytest.fixture
def project(folder):
    return pywapor.Project(folder, BOX, PERIOD, options=OPTIONS)


@pytest.fixture
def two_revisions(monkeypatch):
    """The recipes as a later pywapor would have them: a revision 2 of the soil moisture and of what reads it.

    ``L3-se_root@2`` takes another nd_max, and ``L3-etlook@2`` and ``L3-cfix@2`` read it.
    """
    index = copy.deepcopy(recipe.index())
    texts = {}
    for name in ("L3-se_root", "L3-etlook", "L3-cfix"):
        data = recipe.released(name, 1)
        data["revision"] = 2
        if name != "L3-se_root":
            data["reads"] = {"L3-se_root": 2}
        if name != "L3-cfix":                               # C-Fix has no nd_max: its revision 2 only reads the new one
            model = next(step for stage in data["stages"] for slot in stage.get("derive", ())
                         for step in slot["steps"] if step["step"] == "model")
            model["params"]["normalized_difference_vegetation_index_at_full_vegetation"] = 0.9
        texts[(name, 2)] = json.dumps(data)
        index["recipes"][name]["revisions"]["2"] = {
            "sha256": recipe.sha256_text(texts[(name, 2)]), "retired": None}
    shipped = recipe._text
    monkeypatch.setattr(recipe, "index", lambda: index)
    monkeypatch.setattr(recipe, "_text", lambda name, revision: texts.get((name, int(revision)))
                        or shipped(name, int(revision)))
    return index


@pytest.fixture
def tiles(monkeypatch):
    """WaPOR's UTM grids as one tile, 37M with its true bounds, in place of the catalogue (the network)."""
    from cubit.external import wapor

    def list_tiles(variable):
        size = 300.0 if variable.startswith("L1") else 100.0
        return {"37M": wapor.WaporTile("37M", 32737, (199980.0, 909480.0), (9090400.0, 10000000.0), size)}

    monkeypatch.setattr(wapor, "list_tiles", list_tiles)


#: Plausible values for a cube of made-up inputs, by the registry's variable name.
RANGES = {
    "normalized_difference_vegetation_index": (0.2, 0.8),
    "toa_brightness_temperature_i05": (298.0, 310.0),
    "air_temperature": (293.0, 300.0),
    "dew_point_temperature": (283.0, 288.0),
    "wind_speed_at_10m": (1.0, 4.0),
    "air_pressure_at_mean_sea_level": (101000.0, 101500.0),
    "atmosphere_mass_content_of_water_vapor": (20.0, 35.0),
    "aerosol_optical_thickness_at_550nm": (0.1, 0.3),
    "surface_altitude": (1100.0, 1200.0),
    "surface_albedo_bare_soil": (0.22, 0.30),
    "surface_albedo_full_vegetation": (0.12, 0.18),
    "surface_albedo_bare_soil_level_1": (0.22, 0.30),
    "surface_albedo_full_vegetation_level_1": (0.12, 0.18),
    "surface_albedo": (0.14, 0.24),
    "sensor_zenith_angle": (0.0, 50.0),
    "distance_to_cloud": (0.0, 10000.0),
    "relative_root_zone_soil_moisture": (0.3, 0.8),
    "surface_downwelling_shortwave_flux_in_air": (150.0, 280.0),
    "lwe_precipitation_rate": (0.0, 8.0),
    "number_of_observations": (10.0, 48.0),
    "minimum_stomatal_resistance": (100.0, 200.0),
    "maximum_obstacle_height": (0.5, 3.0),
    "land_mask": (1.0, 1.0),
    "yearly_air_temperature_amplitude": (2.0, 6.0),
    "optimum_air_temperature_for_plant_growth": (20.0, 28.0),
    "vapor_pressure_deficit_stress_slope": (-0.6, -0.3),
    "longwave_transmissivity_term_slope": (0.9, 1.2),
    "longwave_transmissivity_term_offset": (-0.2, 0.0),
    "water_soil_heat_flux_net_radiation_slope": (0.1, 0.3),
    "water_soil_heat_flux_net_radiation_offset": (-80.0, -40.0),
}
STATIC = {
    "surface_altitude", "surface_albedo_bare_soil", "surface_albedo_full_vegetation",
    "surface_albedo_bare_soil_level_1", "surface_albedo_full_vegetation_level_1",
    "minimum_stomatal_resistance", "maximum_obstacle_height", "land_mask",
    "yearly_air_temperature_amplitude", "optimum_air_temperature_for_plant_growth",
    "vapor_pressure_deficit_stress_slope", "longwave_transmissivity_term_slope",
    "longwave_transmissivity_term_offset", "water_soil_heat_flux_net_radiation_slope",
    "water_soil_heat_flux_net_radiation_offset",
}


def cube_of(name: str, stage: str, times, seed: int = 0):
    """The cube a recipe's stage would give its steps, with made-up values: names, dims and units as cubit's."""
    import xarray as xr

    made = pywapor.Recipe.load(name)
    config = made.stage(stage)["config"]
    info = made.data["registry"]["variable_info"]["variables"]
    rng = np.random.default_rng(seed)
    times = np.asarray(times, "datetime64[ns]")
    y = 9919000.0 - 20.0 * np.arange(4)                    # UTM 37 S, metres
    x = 305000.0 + 20.0 * np.arange(5)
    variables = {}
    for variable, spec in config.items():
        if variable in ("masks", "ranges", "time", "comment"):
            continue
        source = spec.get("variable", variable)
        low, high = RANGES[source]
        static = source in STATIC
        shape = (len(y), len(x)) if static else (len(times), len(y), len(x))
        variables[variable] = (
            ("y", "x") if static else ("time", "y", "x"),
            rng.uniform(low, high, shape).astype("float32"),
            {"units": info[source]["units"]},
        )
    cube = xr.Dataset(variables, coords={"time": times, "y": y, "x": x})
    return cube.rio.write_crs("EPSG:32737")
