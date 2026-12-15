"""Plans: recipes at revisions, what reads what, files, removal."""

import json

import pytest

import pywapor

from pywapor import Plan, PlanError


def test_from_name():
    plan = Plan.from_name("WaPOR-L3")
    assert plan.name == "WaPOR-L3"
    assert list(plan.recipes)[:2] == ["L3-RSM-D", "L3-AETI-D"]
    assert plan.layers["L3-T-D"] == "L3-AETI-D"
    with pytest.raises(PlanError, match="no plan"):
        Plan.from_name("WaPOR-L9")


def test_a_layer_brings_its_recipe_and_what_that_reads():
    plan = Plan.from_recipes(["L3-T-D"])
    assert plan.recipes == {"L3-RSM-D": 1, "L3-AETI-D": 1}          # what is read comes first
    assert set(plan.layers) == {"L3-RSM-D", "L3-E-D", "L3-T-D", "L3-I-D", "L3-AETI-D"}
    assert Plan.from_recipes("L3-RSM-D").recipes == {"L3-RSM-D": 1}


def test_removing_a_recipe_takes_its_readers():
    plan = Plan.from_name("WaPOR-L3")
    assert set(plan.remove_recipe("L3-RSM-D")) >= {"L3-RSM-D", "L3-AETI-D"}
    assert "L3-AETI-D" not in plan.recipes and plan.name is None
    plan = Plan.from_name("WaPOR-L3")
    assert plan.remove_recipe("L3-E-D") == ["L3-AETI-D"]            # by a layer's name
    assert "L3-RSM-D" in plan.recipes
    with pytest.raises(PlanError, match="no recipe or layer"):
        plan.remove_recipe("L3-AETI-D")


def test_params_and_files(tmp_path):
    plan = Plan.from_recipes(["L3-AETI-D"], params={"L3-T-D": {"soil_tenacity": 1.5}})
    assert plan.recipes["L3-RSM-D"] == 1
    assert str(plan.recipes["L3-AETI-D"]).startswith("1+custom.")
    doc = plan.to_json(tmp_path / "plan.json")
    assert doc["recipes"]["L3-AETI-D"] == {"revision": 1, "params": {"soil_tenacity": 1.5}}
    again = Plan.from_json(tmp_path / "plan.json")
    assert again.recipes == plan.recipes
    with pytest.raises(pywapor.RecipeError, match="no parameter"):
        Plan.from_recipes(["L3-AETI-D"], params={"L3-AETI-D": {"nope": 1}})
    with pytest.raises(PlanError, match="not in the plan"):
        Plan.from_recipes(["L3-RSM-D"], revisions={"L3-AETI-D": 1})


def test_a_full_file_is_released_until_it_is_edited(tmp_path):
    path = tmp_path / "plan.json"
    Plan.from_name("WaPOR-L3").to_json(path, full=True)
    assert Plan.from_json(path).recipes["L3-AETI-D"] == 1
    doc = json.loads(path.read_text())
    stage = doc["recipes"]["L3-AETI-D"]["recipe"]["stages"][0]
    stage["config"]["normalized_difference_vegetation_index"]["time_dim"]["method"]["lmbda_days"] = 50
    path.write_text(json.dumps(doc))
    edited = Plan.from_json(path)
    assert str(edited.recipes["L3-AETI-D"]).startswith("1+custom.") and edited.recipes["L3-RSM-D"] == 1
    # and it is written in full again, whatever is asked: it is released nowhere
    assert "recipe" in edited.to_json()["recipes"]["L3-AETI-D"]


def test_a_failed_change_leaves_the_plan_as_it_was():
    plan = Plan.from_name("WaPOR-L3")
    before = plan.recipes
    with pytest.raises(PlanError):
        plan.add_recipe("L3-AETI-D", revision=9)
    assert plan.recipes == before and plan.name == "WaPOR-L3"


def test_revisions_follow_what_reads_them(two_revisions):
    assert Plan.from_name("WaPOR-L3").recipes["L3-AETI-D"] == 2
    assert Plan.from_recipes(["L3-T-D"]).recipes == {"L3-RSM-D": 2, "L3-AETI-D": 2}
    # an earlier revision has what it reads at the revision it reads
    assert Plan.from_recipes(["L3-T-D"], revisions={"L3-AETI-D": 1}).recipes == {"L3-RSM-D": 1, "L3-AETI-D": 1}
    # and a recipe takes the latest revision that reads what the plan has
    assert Plan.from_recipes(["L3-T-D"], revisions={"L3-RSM-D": 1}).recipes == {"L3-RSM-D": 1, "L3-AETI-D": 1}
    with pytest.raises(PlanError, match="one revision a recipe"):
        Plan.from_recipes(["L3-T-D"], revisions={"L3-AETI-D": 1, "L3-RSM-D": 2})


def test_a_file_says_the_revisions_it_was_written_with(two_revisions, tmp_path):
    Plan.from_recipes(["L3-T-D"], revisions={"L3-AETI-D": 1}).to_json(tmp_path / "plan.json")
    assert Plan.from_json(tmp_path / "plan.json").recipes == {"L3-RSM-D": 1, "L3-AETI-D": 1}


def test_a_slot_is_named_by_recipe_stage_and_label():
    plan = Plan.from_name("WaPOR-L3")
    assert plan.remove("L3-AETI-D/dekads/derived:stored") == ["L3-AETI-D/dekads/derived:stored"]
    assert plan.to_json()["removed"] == ["L3-AETI-D/dekads/derived:stored"]
    with pytest.raises(PlanError, match="no stage"):
        plan.remove("L3-AETI-D/weeks/derived:stored")
    with pytest.raises(PlanError, match="<recipe>/<stage>/<label>"):
        plan.remove("derived:stored")
