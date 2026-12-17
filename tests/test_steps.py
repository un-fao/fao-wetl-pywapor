"""Steps: each gives what the function written out beside it gives."""

import numpy as np
import pytest
import xarray as xr

from pywapor import steps
from pywapor.recipe import Recipe

from .conftest import cube_of

SOIL = "relative_root_zone_soil_moisture"
FLUXES = ["daily_evaporation", "daily_transpiration", "daily_interception"]
RAIN, HALF_HOURS = "daily_lwe_precipitation_rate", "number_of_observations"


def slot(recipe, stage, name):
    return next(s for s in Recipe.load(recipe).stage(stage)["derive"] if s["name"] == name)


def field(values, times=None):
    values = np.asarray(values, "float32")
    times = np.asarray(times if times is not None else ["2025-01-01"], "datetime64[ns]")
    data = np.broadcast_to(values, (len(times), 1, len(values))).copy()
    return xr.DataArray(data, dims=("time", "y", "x"), coords={"time": times})


def test_fluxes_as_wapor_stores_them():
    # as WaPOR stores them: cut off at 0.1 mm/day, a negative mean as 0, AETI their sum
    values = [-0.3, 0.0, 0.04, 0.1, 0.29999, 0.3, 1.25, 7.0, np.nan]
    cube = xr.Dataset({f: field(values) * (i + 1) for i, f in enumerate(FLUXES)}).assign({SOIL: field(values)})
    made = steps.run(slot("L3-etlook", "dekads", "stored")["steps"], cube)
    fluxes = np.floor(cube[FLUXES].clip(min=0) * 10 + 1e-9) / 10
    for name in FLUXES:
        np.testing.assert_array_equal(made[name], fluxes[name])
    np.testing.assert_array_equal(made["daily_actual_evapotranspiration"], sum(fluxes[f] for f in FLUXES))
    assert float(made["daily_evaporation"][0, 0, 0]) == 0 and SOIL not in made


def test_a_sum_is_described_as_itself():
    parts = ["daily_evaporation", "daily_transpiration", "daily_interception"]
    ds = xr.Dataset({v: ("time", [1.0, 2.0], {"units": "mm day-1", "long_name": v, "short_name": v[6].upper()})
                     for v in parts})

    made = steps.run([{"step": "sum", "name": "daily_actual_evapotranspiration", "of": parts}], ds)
    total = made.daily_actual_evapotranspiration
    assert total.values.tolist() == [3.0, 6.0]
    assert total.attrs["short_name"] == "AETI" and total.attrs["units"] == "mm day-1"
    assert "evapotranspiration" in total.attrs["long_name"]
    assert total.attrs["source_data"] == parts
    assert made.daily_interception.attrs["long_name"] == "daily_interception"

    other = steps.run([{"step": "sum", "name": "my_total", "of": parts}], ds).my_total
    assert "long_name" not in other.attrs and other.attrs["units"] == "mm day-1"


def test_soil_moisture_as_wapor_stores_it():
    cube = xr.Dataset({SOIL: field([0.0, 0.0004, 0.001, 0.4567, 0.9999, 1.0, np.nan])})
    made = steps.run(slot("L3-se_root", "dekads", "stored")["steps"], cube)
    np.testing.assert_array_equal(made[SOIL], (np.floor(cube[[SOIL]] * 1000) / 1000)[SOIL])


def test_rain_summed_until_june_2024():
    # written out: the mean rate back to the sum of the half hours with a pass
    times = ["2024-05-30", "2024-05-31", "2024-06-01", "2024-06-02"]
    cube = xr.Dataset({RAIN: field([4.8, 0.0, 9.6], times).assign_attrs(units="mm day-1"),
                       HALF_HOURS: field([12.0, 48.0, 24.0], times)})
    step = slot("L3-etlook", "daily", "et_look")["steps"][0]
    assert step["step"] == "scale_by_count_before"
    made = steps.run([step], cube)
    summed = (cube[HALF_HOURS] / 48).where(cube.time < np.datetime64("2024-06-01"), 1)
    np.testing.assert_array_equal(made[RAIN], cube[RAIN] * summed)
    np.testing.assert_allclose(made[RAIN][:, 0, 0], [1.2, 1.2, 4.8, 4.8], rtol=1e-6)
    assert made[RAIN].attrs == {"units": "mm day-1"}


def test_level_1_albedo_where_level_2_has_none():
    nan = np.nan
    bare, full = "surface_albedo_bare_soil", "surface_albedo_full_vegetation"
    cube = xr.Dataset({bare: field([0.18, nan, 0.18, nan]).assign_attrs(units="1"), full: field([0.19, 0.19, nan, nan]),
                       f"{bare}_level_1": field([0.15, 0.15, 0.15, nan]), f"{full}_level_1": field([0.16] * 4)})
    step = slot("L3-se_root", "overpasses", "se_root")["steps"][0]
    assert step["step"] == "fill_from"
    made = steps.run([step], cube)
    # both from one level in every pixel, also where one of level 2's maps has a value
    np.testing.assert_array_equal(made[bare][0, 0], np.float32([0.18, 0.15, 0.15, nan]))
    np.testing.assert_array_equal(made[full][0, 0], np.float32([0.19, 0.16, 0.16, 0.16]))
    assert made[bare].attrs == {"units": "1"} and made[bare].dtype == "float32"
    assert set(made) == {bare, full} == steps.variables_after([step], set(cube))


def test_dekad_mean():
    times = np.arange("2025-01-01", "2025-03-01", dtype="datetime64[D]")
    cube = xr.Dataset({"a": field([1.0, np.nan], times) * xr.DataArray(
        np.arange(len(times), dtype="float32"), dims="time", coords={"time": times.astype("datetime64[ns]")})})
    made = steps.run([{"step": "dekad_mean"}], cube)
    assert [str(t)[:10] for t in made.time.values] == [
        "2025-01-01", "2025-01-11", "2025-01-21", "2025-02-01", "2025-02-11", "2025-02-21"]
    np.testing.assert_allclose(made["a"][:, 0, 0], [4.5, 14.5, 25.0, 35.5, 45.5, 54.5])     # the 31st is in the third


def test_keep_select_rename_where_not():
    cube = xr.Dataset({"a": field([1.0, 2.0]), "b": field([3.0, 4.0]), "mask": field([1.0, 0.0])})
    assert list(steps.run([{"step": "select", "variables": ["b"]}], cube)) == ["b"]
    kept = steps.run([{"step": "select", "variables": ["b"]}, {"step": "keep", "variables": ["a"]}], cube)
    assert set(kept) == {"a", "b"}
    assert list(steps.run([{"step": "rename", "names": {"a": "c"}}], cube)) == ["c", "b", "mask"]
    masked = steps.run([{"step": "select", "variables": ["a"]},
                        {"step": "where_not", "mask": "mask", "equals": 1, "value": 9}], cube)
    np.testing.assert_array_equal(masked["a"][0, 0], [9.0, 2.0])


def test_the_key_says_what_is_computed(monkeypatch):
    one = [{"step": "floor", "precision": 0.1}]
    assert steps.key(one) == steps.key([{"step": "floor", "precision": 0.1, "comment": "why"}])
    assert steps.key(one) != steps.key([{"step": "floor", "precision": 0.01}])
    before = steps.key(one)
    monkeypatch.setitem(steps.VERSIONS, "floor", 2)
    assert steps.key(one) != before
    model = slot("L3-se_root", "overpasses", "se_root")["steps"]
    import surflux

    assert f"surflux {surflux.__version__}" in steps.key(model) and "surflux" not in before
    with pytest.raises(ValueError, match="unknown step"):
        steps.key([{"step": "nope"}])


def test_se_root_as_the_script_runs_it():
    """The frozen step, every default written out, against a plain call with the three parameters that differ."""
    import surflux

    times = ["2025-01-03T10:41", "2025-01-04T10:22", "2025-01-06T11:02"]
    cube = cube_of("L3-se_root", "overpasses", times)
    recipe = slot("L3-se_root", "overpasses", "se_root")
    ours = steps.run(recipe["steps"], cube)

    params = {"wind_speed_observation_height": 10,
              "normalized_difference_vegetation_index_at_full_vegetation": 0.85,
              "sensor_band_central_radiation_wavelength": 11.5382752927963}
    weights = ["sensor_zenith_angle", "distance_to_cloud"]
    theirs = surflux.se_root.model("v3").apply_to(cube, units="convert", params=params)
    theirs = theirs.assign({name: cube[name] for name in weights})
    for name in recipe["variables"]:
        np.testing.assert_array_equal(ours[name].values, theirs[name].values)
    assert np.isfinite(ours[SOIL].values).mean() > 0.9
    assert 0 <= float(ours[SOIL].min()) and float(ours[SOIL].max()) <= 1 and float(ours[SOIL].std()) > 0


def test_et_look_as_the_script_runs_it():
    import surflux

    times = np.arange("2024-05-30", "2024-06-03", dtype="datetime64[D]") + np.timedelta64(9 * 60 + 30, "m")
    cube = cube_of("L3-etlook", "daily", times)
    recipe = slot("L3-etlook", "daily", "et_look")
    ours = steps.run(recipe["steps"], cube)

    params = {"normalized_difference_vegetation_index_at_full_vegetation": 0.85,
              "vegetation_area_fraction_at_maximum_leaf_area_index": 0.968,
              "soil_resistance_exponent": -1.5, "soil_tenacity": 2.0,
              "wind_speed_measurement_height": 10, "wind_speed_observation_height": 2}
    summed = (cube[HALF_HOURS] / 48).where(cube.time < np.datetime64("2024-06-01"), 1)
    theirs = cube.assign({RAIN: (cube[RAIN] * summed).assign_attrs(cube[RAIN].attrs)})
    theirs = surflux.etlook.model("v2").apply_to(theirs, outputs=FLUXES, params=params, units="convert")
    for name in FLUXES:
        np.testing.assert_array_equal(ours[name].values, theirs[name].values)
        assert np.isfinite(ours[name].values).mean() > 0.9 and float(ours[name].std()) > 0


def test_dekads_cut_off_with_a_mask_set_to_one():
    # The dekad's mean cut off at 0.001, and 1 on open water (no shipped recipe has this chain; one of your own can)
    import pandas as pd

    times = (np.arange("2025-01-01", "2025-02-01", dtype="datetime64[D]") + np.timedelta64(9, "h")).astype(
        "datetime64[ns]")
    rng = np.random.default_rng(1)
    soil = xr.DataArray(rng.uniform(0, 1, (len(times), 2, 3)).astype("float32"), dims=("time", "y", "x"),
                        coords={"time": times})
    soil[3:7, 0, 0] = np.nan
    cube = xr.Dataset({SOIL: soil, "open_water": (("y", "x"), np.array([[0.0, 1.0, np.nan], [0.0, 0.0, 1.0]]))})
    made = steps.run([
        {"step": "select", "variables": [SOIL]}, {"step": "dekad_mean"}, {"step": "floor", "precision": 0.001},
        {"step": "where_not", "mask": "open_water", "equals": 1, "value": 1},
    ], cube)

    day = cube.time.dt.day
    dekad = (cube.time.dt.floor("D") - pd.to_timedelta((day - 1) % 10 + 10 * (day == 31), "D")).rename("dekad")
    mean = np.floor(cube[[SOIL]].groupby(dekad).mean() * 1000) / 1000
    theirs = mean.where(cube["open_water"] != 1, 1).rename(dekad="time")
    xr.testing.assert_identical(made[SOIL].transpose("time", "y", "x"), theirs[SOIL].transpose("time", "y", "x"))
    assert float(made[SOIL][0, 0, 1]) == 1 and len(made.time) == 3


def test_seen_on_land():
    # Land at the centre and no flagged pixel within the radius, in pixels (a step for a recipe of your own)
    from scipy import ndimage

    rng = np.random.default_rng(2)
    shape = (3, 30, 40)
    cube = xr.Dataset({
        "scene_classification": (("time", "y", "x"), rng.integers(0, 12, shape).astype("float32")),
        "cloud_binary_mask": (("time", "y", "x"), (rng.uniform(size=shape) > 0.995).astype("float32")),
    }, coords={"time": np.arange("2025-01-01", "2025-01-04", dtype="datetime64[D]").astype("datetime64[ns]")})
    seen_on_land = {"step": "seen_on_land", "classes": "scene_classification", "land": [4, 5, 6],
                    "flag": "cloud_binary_mask", "radius": 5, "name": "normalized_difference_vegetation_index"}
    made = steps.run([seen_on_land], cube)

    flag = cube["cloud_binary_mask"].chunk({"y": -1, "x": -1})
    beyond = xr.apply_ufunc(lambda flagged: ndimage.distance_transform_edt(flagged == 0) > 5, flag,
                            input_core_dims=[["y", "x"]], output_core_dims=[["y", "x"]], vectorize=True,
                            dask="parallelized", output_dtypes=[bool])
    seen = cube["scene_classification"].isin((4, 5, 6)) & beyond
    theirs = xr.where(seen, 1.0, np.nan)
    name = "normalized_difference_vegetation_index"
    assert list(made) == [name]
    np.testing.assert_array_equal(made[name].values, theirs.values)
    assert 0 < np.isfinite(made[name].values).mean() < 0.5
    # and the model takes it from there
    quality = "dekads_since_valid_normalized_difference_vegetation_index"
    counted = steps.run([seen_on_land, {"step": "model", "model": "quality", "outputs": [quality], "args": {},
                                        "params": {}, "units": "check"}], cube)
    assert quality in counted
