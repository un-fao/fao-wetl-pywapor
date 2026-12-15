"""Recipes: the shipped revisions, the hash lock, custom recipes, the rules."""

import json

import pytest

import pywapor

from pywapor import recipe, steps
from pywapor.recipe import Recipe, RecipeError


def test_the_shipped_revisions_match_the_index():
    assert recipe.check_index() == []


def test_an_edited_revision_trips_the_lock(monkeypatch):
    shipped = recipe._text
    monkeypatch.setattr(recipe, "_text", lambda name, revision: shipped(name, revision).replace(
        '"soil_tenacity": 2.0', '"soil_tenacity": 1.5'))
    problems = recipe.check_index()
    assert any("L3-AETI-D@1 was edited after its release" in p for p in problems)
    assert not any("L3-RSM-D@1 was edited" in p for p in problems)


def test_a_layer_resolves_to_its_recipe():
    assert recipe.resolve("L3-T-D") == "L3-AETI-D"
    assert recipe.resolve("L3-AETI-D") == "L3-AETI-D"
    assert recipe.resolve("L3-RSM-D") == "L3-RSM-D"
    with pytest.raises(RecipeError, match="neither a recipe nor a layer"):
        recipe.resolve("L3-NOPE-D")


def test_load():
    made = Recipe.load("L3-E-D")
    assert (made.name, made.revision, made.label, made.custom) == ("L3-AETI-D", 1, "L3-AETI-D@1", None)
    assert set(made.layers) == {"L3-E-D", "L3-T-D", "L3-I-D", "L3-AETI-D"}
    assert made.reads == {"L3-RSM-D": 1}
    with pytest.raises(RecipeError, match="no revision 7"):
        Recipe.load("L3-AETI-D", 7)


def test_params_make_a_custom_recipe():
    made = Recipe.load("L3-AETI-D")
    custom = made.with_params({"soil_tenacity": 1.5})
    assert custom.custom and custom.label.startswith("L3-AETI-D@1+custom.")
    assert custom.params == {"soil_tenacity": 1.5}
    # the same value is the released revision again, a comment changes nothing
    assert made.with_params({"soil_tenacity": 2.0}).custom is None
    data = json.loads(json.dumps(made.data))
    data["comment"] = "mine"
    assert Recipe.from_data(data).custom is None
    with pytest.raises(RecipeError, match="no parameter"):
        made.with_params({"soil_tenacitee": 1.5})


def test_a_parameter_two_models_share_is_set_where_it_is():
    made = Recipe.load("L3-RSM-D").with_params(
        {"normalized_difference_vegetation_index_at_full_vegetation": 0.9})
    model = made.stage("overpasses")["derive"][0]["steps"][0]
    assert model["params"]["normalized_difference_vegetation_index_at_full_vegetation"] == 0.9


def test_the_radiation_rule_depends_on_the_box():
    made = Recipe.load("L3-AETI-D")
    radiation = "daily_surface_downwelling_shortwave_flux_in_air"
    mwea, applied = made.bound_to([37.30, -0.75, 37.34, -0.71])
    assert applied == [] and mwea["stages"][0]["config"][radiation]["products"] == ["msg.lsasaf-mdidssf"]
    cauca, applied = made.bound_to([-76.1, 4.4, -75.9, 4.8])
    assert applied == ["radiation outside MSG's 0 degree disc"]
    assert cauca["stages"][0]["config"][radiation]["products"] == ["geos5.fp-radiation-mean"]
    # the recipe itself is as it was
    assert made.stage("daily")["config"][radiation]["products"] == ["msg.lsasaf-mdidssf"]


@pytest.mark.parametrize("name", recipe.names())
def test_a_revision_names_every_default_its_models_take(name):
    """A frozen revision leaves no parameter to surflux's defaults, so a default changed there does not move it."""
    import surflux

    for revision in recipe.revisions(name):
        made = Recipe.load(name, revision)
        for stage in made.stages:
            cube = {k for k in stage["config"] if k not in ("masks", "ranges", "time", "comment")}
            for slot in stage.get("derive", ()):
                steps.check(slot["steps"])
                for i, step in enumerate(slot["steps"]):
                    if step["step"] != "model":
                        continue
                    model = getattr(surflux, step["model"]).model(**step["args"])
                    available = steps.variables_after(slot["steps"][:i], cube) | {
                        "latitude", "longitude", "day_of_year", "year", "decimal_hour_utc"}
                    taken = {*step["params"], *step.get("given", ())}     # given: read off the cube as it is
                    left = model.plan(step["outputs"], available, overrides=taken).defaults
                    assert not left, f"{made.label} {stage['name']}/{slot['name']} leaves {sorted(left)} to surflux"


def test_recipes_and_plans_are_listed():
    listed = pywapor.recipes()
    assert listed["L3-AETI-D"]["reads"] == {"L3-RSM-D": 1}
    assert "lsasaf" in listed["L3-AETI-D"]["logins"] and "viirs.snpp" in listed["L3-RSM-D"]["sources"]
    assert pywapor.plans()["WaPOR-L3"][:2] == ["L3-RSM-D", "L3-AETI-D"]
