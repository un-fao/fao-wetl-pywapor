"""Projects: the box and period, loading a plan, the folder's pins, removal, what a run asks of cubit."""

import json

import pytest

import pywapor

from pywapor import Plan, PlanError, Project, RecipeSet, RecipeSetError, pins

from .conftest import BOX, OPTIONS, PERIOD


def test_a_polygon_is_not_taken_yet(folder):
    polygon = {"type": "Polygon", "coordinates": [[[37.3, -0.75], [37.34, -0.75], [37.34, -0.71], [37.3, -0.75]]]}
    for extent in (polygon, "area.geojson", 5):
        with pytest.raises(NotImplementedError, match="bounding box"):
            Project(folder, extent, PERIOD)
    shapely = pytest.importorskip("shapely.geometry")
    with pytest.raises(NotImplementedError, match="bounding box"):
        Project(folder, shapely.box(*BOX), PERIOD)


def test_the_box_and_the_period_are_checked(folder):
    with pytest.raises(ValueError, match="west of"):
        Project(folder, [37.34, -0.75, 37.30, -0.71], PERIOD)
    with pytest.raises(ValueError, match="4 values|xmin, ymin"):
        Project(folder, [37.30, -0.75, 37.34], PERIOD)
    with pytest.raises(ValueError, match="before its first"):
        Project(folder, BOX, ["2025-02-01", "2025-01-01"])
    with pytest.raises(ValueError, match="not a date"):
        Project(folder, BOX, ["January", "2025-01-20"])


def test_the_period_is_whole_dekads(folder):
    import datetime

    assert Project(folder, BOX, ["2025-01-05", "2025-02-25"]).period == ("2025-01-01", "2025-02-28")
    assert Project(folder, BOX, [datetime.date(2024, 2, 21), datetime.date(2024, 2, 21)]).period == (
        "2024-02-21", "2024-02-29")
    assert Project(folder, BOX, PERIOD).period == tuple(PERIOD)


def test_options_are_for_how_a_run_goes(folder):
    assert Project(folder, BOX, PERIOD, options={"memory_limit_gb": 8}).options == {"memory_limit_gb": 8}
    with pytest.raises(ValueError, match="recipe's"):
        Project(folder, BOX, PERIOD, options={"reference_crs": "EPSG:32636"})


def test_loading_binds_the_chain(project):
    with pytest.raises(PlanError, match="no plan is loaded"):
        project.plan
    plan = project.load_recipes(name="WaPOR-L3")
    assert project.plan is plan and plan.name == "WaPOR-L3"
    chain = plan._cubit
    assert list(chain)[:5] == ["L3-se_root.overpasses", "L3-se_root.days", "L3-se_root.dekads",
                               "L3-etlook.daily", "L3-etlook.dekads"]
    # the smoother reads 60 days before the period and 70 after it
    assert tuple(chain["L3-se_root.overpasses"].period) == ("2024-11-02", "2025-03-31")
    assert tuple(chain["L3-etlook.daily"].period) == tuple(PERIOD)
    assert chain["L3-se_root.overpasses"].options["reference_crs"] == "EPSG:32737"
    assert "L3-se_root/overpasses/raw:viirs.snpp" in plan.slots
    assert not any("/axis:" in slot for slot in plan.slots)
    assert set(plan.status().values()) == {"to build", "not stored"}
    assert "0 of" in repr(plan)


def test_load_recipes_takes_one_thing(project, tmp_path):
    with pytest.raises(TypeError):
        project.load_recipes()
    with pytest.raises(TypeError):
        project.load_recipes(RecipeSet.from_name("WaPOR-L3"), name="WaPOR-L3")
    RecipeSet.from_recipes(["L3-se_root"]).to_json(tmp_path / "recipes.json")
    assert project.load_recipes(json=tmp_path / "recipes.json").recipes == {"L3-se_root": 1}
    assert project.load_recipes("WaPOR-L3").name == "WaPOR-L3"


def test_the_folder_keeps_its_revisions(folder, two_revisions):
    first = Project(folder, BOX, PERIOD, options=OPTIONS)
    first.load_recipes(RecipeSet.from_layers(["L3-T-D"], revisions={"L3-etlook": 1}))
    assert pins.pinned(folder) == {"L3-se_root": 1, "L3-etlook": 1}

    # another project in the folder, no revision asked: the folder's, not the latest
    second = Project(folder, [37.36, -0.75, 37.40, -0.71], PERIOD, options=OPTIONS)
    assert second.load_recipes(RecipeSet.from_layers(["L3-T-D"])).recipes == {"L3-se_root": 1, "L3-etlook": 1}
    with pytest.raises(pins.PinError, match="has revision 1, the recipe set asks for 2"):
        second.load_recipes(RecipeSet.from_recipes(["L3-se_root"], revisions={"L3-se_root": 2}))
    assert second.plan.recipes == {"L3-se_root": 1, "L3-etlook": 1}          # the plan that was loaded stays

    # elsewhere the latest
    other = Project(folder.parent / "other", BOX, PERIOD, options=OPTIONS)
    assert other.load_recipes(RecipeSet.from_layers(["L3-T-D"])).recipes == {"L3-se_root": 2, "L3-etlook": 2}

    assert second.upgrade() == {"L3-se_root": (1, 2), "L3-etlook": (1, 2)}
    assert second.plan.recipes == {"L3-se_root": 2, "L3-etlook": 2}
    assert second.upgrade() == {}
    history = json.loads((folder / "pywapor.json").read_text())["history"]
    assert [next(k for k in entry if k not in ("at", "pywapor")) for entry in history] == ["pinned", "moved"]


def test_a_recipe_the_folder_has_from_a_later_pywapor(folder, two_revisions, monkeypatch):
    Project(folder, BOX, PERIOD, options=OPTIONS).load_recipes(name="WaPOR-L3")      # at revision 2
    monkeypatch.undo()                                                           # this pywapor has revision 1 only
    with pytest.raises(RecipeSetError, match="does not have"):
        Project(folder, BOX, PERIOD, options=OPTIONS).load_recipes(name="WaPOR-L3")


def test_a_custom_recipe_has_stores_of_its_own(project, folder):
    def func(chain, stage, slot):
        return chain[stage].stages[slot].manifest["func"]

    released = project.load_recipes(RecipeSet.from_layers(["L3-T-D"]))._cubit
    custom = project.load_recipes(
        RecipeSet.from_layers(["L3-T-D"], params={"L3-etlook": {"soil_tenacity": 1.5}}))._cubit
    assert "pywapor L3-etlook@1 |" in func(released, "L3-etlook.daily", "derived:et_look")
    assert "pywapor L3-etlook@1+custom." in func(custom, "L3-etlook.daily", "derived:et_look")
    assert '"soil_tenacity":1.5' in func(custom, "L3-etlook.daily", "derived:et_look")
    # what it reads is the released recipe, and the downloads are shared
    assert func(custom, "L3-se_root.overpasses", "derived:se_root") == func(
        released, "L3-se_root.overpasses", "derived:se_root")
    dem = "raw:copernicus-dem.glo30"
    assert custom["L3-etlook.daily"].path(dem) == released["L3-etlook.daily"].path(dem)
    kept = json.loads((folder / "pywapor.json").read_text())["custom"]
    (label,) = kept
    assert label.startswith("L3-etlook@1+custom.") and kept[label]["recipe"] == "L3-etlook"


def test_removing_a_slot_takes_what_is_made_from_it(project):
    plan = project.load_recipes(RecipeSet.from_layers(["L3-T-D"]))
    chain = plan._cubit
    gone = plan.remove_slot("L3-se_root/overpasses/derived:se_root")
    assert plan._cubit["L3-se_root.overpasses"] is chain["L3-se_root.overpasses"]     # the same plans underneath
    assert {"L3-se_root/days/derived:days", "L3-se_root/dekads/derived:stored",
            "L3-etlook/daily/derived:et_look", "L3-etlook/dekads/derived:stored"} <= set(gone)
    assert not any("/raw:" in slot for slot in gone)
    assert plan.status()["L3-etlook/daily/derived:et_look"] == "removed"
    assert plan.status()["L3-etlook/daily/aligned:surface_albedo"] == "to build"
    assert plan.recipes == {"L3-se_root": 1, "L3-etlook": 1}                       # removal makes nothing custom
    assert plan.remove_slot("L3-se_root/dekads/derived:stored") == []                   # gone already

    # a download another stage reads out of this one's store
    plan = project.load_recipes(name="WaPOR-L3")
    gone = plan.remove_slot("L3-se_root/overpasses/raw:sentinel-2-aws.20m")
    assert "L3-etlook/daily/aligned:surface_albedo" in gone
    with pytest.raises(PlanError, match="has no slot"):
        plan.remove_slot("L3-se_root/overpasses/raw:nope")
    assert plan.removed == gone


def stub(plan, pending=()):
    """Have the cubit plans record what a run asks of them instead of building."""
    from cubit.plan import Materialized

    calls = []
    for stage_id, made in plan._cubit.items():
        def materialize(*labels, _id=stage_id, **kwargs):
            calls.append((_id, labels, kwargs))
            out = Materialized()
            if _id in pending and kwargs.get("wait") is False:
                out.pending["raw:era5.single-levels-cds"] = "2 of 3 orders"
            return out
        made.materialize = materialize
    return calls


def test_a_run_starts_at_the_ends_of_the_chain(project):
    plan = project.load_recipes(name="WaPOR-L3")
    calls = stub(plan)
    result = project.run()
    # cubit has each stage run the ones it reads first; the longest chain goes first, so its orders are placed first
    assert [(stage, labels) for stage, labels, _ in calls] == [
        ("L3-etlook.dekads", ()), ("L3-cfix.dekads", ()), ("L3-se_root.dekads", ()),
        # a quality layer is read off the raw stores: the passes on the grid are not written
        ("L3-ndvi_quality.passes", ("discovery", "raw", "derived"))]
    assert all(kwargs == {"wait": False} for _, _, kwargs in calls)
    assert not result.ok and result["L3-T-D"] is False and set(result) == set(plan.layers)

    calls.clear()
    project.run("L3-RSM-D")
    assert [stage for stage, _, _ in calls] == ["L3-se_root.dekads"]
    calls.clear()
    project.run("L3-T-D")
    assert [stage for stage, _, _ in calls] == ["L3-etlook.dekads"]


def test_a_run_waits_for_what_was_ordered(project):
    plan = project.load_recipes(RecipeSet.from_layers(["L3-T-D"]))
    calls = stub(plan, pending={"L3-etlook.dekads"})
    project.run()
    assert [(stage, kwargs) for stage, _, kwargs in calls] == [
        ("L3-etlook.dekads", {"wait": False}), ("L3-se_root.dekads", {"wait": False}), ("L3-etlook.dekads", {})]


def test_a_run_with_slots_removed_names_what_to_write(project):
    plan = project.load_recipes(RecipeSet.from_layers(["L3-T-D"]))
    plan.remove_slot("L3-etlook/dekads/derived:stored")
    calls = stub(plan)
    project.run()
    stages = [stage for stage, _, _ in calls]
    # nothing is on disk, so what reads another stage's slot is left with it
    assert stages == ["L3-se_root.overpasses", "L3-etlook.daily"]
    first, daily = (set(labels) for _, labels, _ in calls)
    assert all(kwargs == {"upstream": False} for _, _, kwargs in calls)
    assert "derived:se_root" in first and "cube" not in first and "raw:viirs.snpp" in first
    # its downloads only: every variable is put on Sentinel-2's grid, read off the overpasses stage's store,
    # which this stub never wrote. In a real run that store is there by now and the aligned slots follow.
    assert "raw:imerg.late-microwave" in daily and all(label.startswith("raw:") for label in daily)
    assert "raw:sentinel-2-aws.20m" not in daily            # the overpasses stage's store, not this one's to write


def test_open_before_a_run(project):
    project.load_recipes(name="WaPOR-L3")
    with pytest.raises(pywapor.NotBuilt, match=r"project.run\('L3-T-D'\)"):
        project.open("L3-T-D")
    with pytest.raises(PlanError, match="no daily series"):
        project.open("L3-AETI-D", daily=True)
    with pytest.raises(RecipeSetError, match="no layer"):
        project.open("L2-T-D")
    with pytest.raises(RecipeSetError, match="is a recipe, not a layer"):
        project.run("L3-etlook")


def test_set_passwords_asks_for_what_is_missing(project, monkeypatch):
    import lazy_dino

    plan = project.load_recipes(name="WaPOR-L3")
    plan._credentials = lambda: {"cds": {"resolved": True}, "lsasaf": {"resolved": False}}
    asked = []
    monkeypatch.setattr(lazy_dino, "login", asked.append)
    project.set_passwords()
    assert asked == ["lsasaf"]
    project.set_passwords(again=True)
    assert asked == ["lsasaf", "cds", "lsasaf"]


def test_the_logins_of_a_plan(project):
    needed = project.load_recipes(name="WaPOR-L3")._credentials()
    assert {"cds", "cdse_s3", "laads_https", "lsasaf"} <= set(needed)
    assert "L3-se_root/overpasses/raw:viirs.snpp" in needed["laads_https"]["slots"]


def test_every_revision_plans_over_its_example(tmp_path, tiles):
    """Each shipped revision binds, offline, over the box and period it names as its example."""
    from pywapor import recipe

    for name in recipe.names():
        for revision in recipe.revisions(name):
            example = recipe.released(name, revision)["example"]
            made = Project(tmp_path / f"{name}-{revision}", example["bb"], example["period"], options=OPTIONS)
            plan = made.load_recipes(RecipeSet.from_recipes([name], revisions={name: revision}))
            assert set(plan.layers) >= set(recipe.released(name, revision)["layers"])
            assert any(slot.startswith(f"{name}/") and "/derived:" in slot for slot in plan.slots)


def test_a_grid_of_wapor_is_the_tile_the_box_is_in(tiles):
    from pywapor import grids

    grid = {"kind": "wapor_tile", "layer": "L2-UTM-RSM-D"}
    tile, options = grids.bind(grid, BOX)
    assert tile.code == "37M" and options == {}
    # a box no one tile holds: across the tile's western edge
    with pytest.raises(NotImplementedError, match="one tile a project"):
        grids.bind(grid, [36.2, -0.75, 36.4, -0.71])


def test_the_pages_and_the_login_messages_go_by_our_name(project, monkeypatch):
    import cubit
    from lazy_dino import credentials

    monkeypatch.setattr(credentials, "LOGIN_CALL", "unset")
    project.load_recipes(name="WaPOR-L3")
    assert credentials.login_call("cds") == "pywapor.collect.login('cds')"
    with project.live(poll=60) as view:
        assert view.name == "pywapor"
    with pywapor.browse(project.folder, poll=60) as view:
        assert view.name == "pywapor" and isinstance(view, cubit.LiveView)


def test_a_recipe_set_made_from_a_plan_is_not_the_plan(project, tmp_path):
    project.load_recipes("WaPOR-L3")
    before = project.plan.recipes
    project.plan.to_json(tmp_path / "recipes.json")
    for made in (project.plan.from_name("WaPOR-L3"), project.plan.from_recipes(["L3-se_root"]),
                 project.plan.from_json(tmp_path / "recipes.json")):
        assert type(made) is RecipeSet
    assert type(project.plan) is Plan
    assert project.plan.recipes == before
