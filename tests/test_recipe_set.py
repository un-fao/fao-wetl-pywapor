"""Recipe sets: recipes at revisions, what reads what, files, removal."""

import json

import pytest

import pywapor

from pywapor import RecipeSet, RecipeSetError


def test_from_name():
    made = RecipeSet.from_name("WaPOR3-L3-D")
    assert made.name == "WaPOR3-L3-D"
    assert list(made.recipes)[:2] == ["L3-se_root", "L3-etlook"]
    assert made.layers["L3-T-D"] == "L3-etlook"
    with pytest.raises(RecipeSetError, match="no recipe set"):
        RecipeSet.from_name("WaPOR-L9")


def test_a_layer_brings_its_recipe_and_what_that_reads():
    made = RecipeSet.from_layers(["L3-T-D"])
    assert made.recipes == {"L3-se_root": 1, "L3-etlook": 1}          # what is read comes first
    assert set(made.layers) == {"L3-RSM-D", "L3-E-D", "L3-T-D", "L3-I-D", "L3-AETI-D"}
    assert RecipeSet.from_recipes("L3-se_root").recipes == {"L3-se_root": 1}


def test_layers_and_recipes_are_not_taken_for_each_other():
    with pytest.raises(pywapor.RecipeError, match="L3-T-D is a layer, made by L3-etlook"):
        RecipeSet.from_recipes(["L3-T-D"])
    with pytest.raises(pywapor.RecipeError, match="no layer 'L3-etlook'"):
        RecipeSet.from_layers(["L3-etlook"])
    assert RecipeSet.from_layers(["L3-T-D", "L3-E-D"]).recipes == RecipeSet.from_recipes(["L3-etlook"]).recipes


def test_removing_a_recipe_takes_its_readers():
    made = RecipeSet.from_name("WaPOR3-L3-D")
    assert set(made.remove_recipe("L3-se_root")) >= {"L3-se_root", "L3-etlook"}
    assert "L3-etlook" not in made.recipes and made.name is None
    made = RecipeSet.from_name("WaPOR3-L3-D")
    with pytest.raises(RecipeSetError, match="L3-E-D is a layer, made by L3-etlook"):
        made.remove_recipe("L3-E-D")
    assert made.remove_recipe("L3-etlook") == ["L3-etlook"]
    assert "L3-se_root" in made.recipes
    with pytest.raises(RecipeSetError, match="no recipe 'L3-etlook' here"):
        made.remove_recipe("L3-etlook")


def test_params_and_files(tmp_path):
    made = RecipeSet.from_recipes(["L3-etlook"], params={"L3-etlook": {"soil_tenacity": 1.5}})
    assert made.recipes["L3-se_root"] == 1
    assert str(made.recipes["L3-etlook"]).startswith("1+custom.")
    doc = made.to_json(tmp_path / "recipes.json")
    assert doc["recipes"]["L3-etlook"] == {"revision": 1, "params": {"soil_tenacity": 1.5}}
    again = RecipeSet.from_json(tmp_path / "recipes.json")
    assert again.recipes == made.recipes
    with pytest.raises(pywapor.RecipeError, match="no parameter"):
        RecipeSet.from_recipes(["L3-etlook"], params={"L3-etlook": {"nope": 1}})
    with pytest.raises(RecipeSetError, match="not in the recipe set"):
        RecipeSet.from_recipes(["L3-se_root"], revisions={"L3-etlook": 1})


def test_a_full_file_is_released_until_it_is_edited(tmp_path):
    path = tmp_path / "recipes.json"
    RecipeSet.from_name("WaPOR3-L3-D").to_json(path, full=True)
    assert RecipeSet.from_json(path).recipes["L3-etlook"] == 1
    doc = json.loads(path.read_text())
    stage = doc["recipes"]["L3-etlook"]["recipe"]["stages"][0]
    stage["config"]["normalized_difference_vegetation_index"]["time_dim"]["method"]["lmbda_days"] = 50
    path.write_text(json.dumps(doc))
    edited = RecipeSet.from_json(path)
    assert str(edited.recipes["L3-etlook"]).startswith("1+custom.") and edited.recipes["L3-se_root"] == 1
    # and it is written in full again, whatever is asked: it is released nowhere
    assert "recipe" in edited.to_json()["recipes"]["L3-etlook"]


def test_a_failed_change_leaves_the_set_as_it_was():
    made = RecipeSet.from_name("WaPOR3-L3-D")
    before = made.recipes
    with pytest.raises(RecipeSetError):
        made.add_recipe("L3-etlook", revision=9)
    assert made.recipes == before and made.name == "WaPOR3-L3-D"


def test_revisions_follow_what_reads_them(two_revisions):
    assert RecipeSet.from_name("WaPOR3-L3-D").recipes["L3-etlook"] == 2
    assert RecipeSet.from_layers(["L3-T-D"]).recipes == {"L3-se_root": 2, "L3-etlook": 2}
    # an earlier revision has what it reads at the revision it reads
    assert RecipeSet.from_layers(["L3-T-D"], revisions={"L3-etlook": 1}).recipes == {"L3-se_root": 1, "L3-etlook": 1}
    # and a recipe takes the latest revision that reads what the set has
    assert RecipeSet.from_layers(["L3-T-D"], revisions={"L3-se_root": 1}).recipes == {"L3-se_root": 1, "L3-etlook": 1}
    with pytest.raises(RecipeSetError, match="one revision a recipe"):
        RecipeSet.from_layers(["L3-T-D"], revisions={"L3-etlook": 1, "L3-se_root": 2})


def test_a_file_says_the_revisions_it_was_written_with(two_revisions, tmp_path):
    RecipeSet.from_layers(["L3-T-D"], revisions={"L3-etlook": 1}).to_json(tmp_path / "recipes.json")
    assert RecipeSet.from_json(tmp_path / "recipes.json").recipes == {"L3-se_root": 1, "L3-etlook": 1}


def test_a_slot_is_named_by_recipe_stage_and_label():
    made = RecipeSet.from_name("WaPOR3-L3-D")
    assert made.remove_slot("L3-etlook/dekads/derived:stored") == ["L3-etlook/dekads/derived:stored"]
    assert made.to_json()["removed"] == ["L3-etlook/dekads/derived:stored"]
    with pytest.raises(RecipeSetError, match="no stage"):
        made.remove_slot("L3-etlook/weeks/derived:stored")
    with pytest.raises(RecipeSetError, match="<recipe>/<stage>/<label>"):
        made.remove_slot("derived:stored")
