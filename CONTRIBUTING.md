# Working on pywapor

## Tests

The tests need pywapor's libraries (`pyproject.toml`) in the environment, and
read the package from `src`:

```bash
PYTHONPATH=src python -m pytest tests
```

## Recipes

`recipes-src/<NAME>.json` is the short form of a recipe, as it is written.
`tools/freeze_recipe.py <NAME>` writes the released form,
`src/pywapor/recipes/<NAME>/<N>.json`, with every default filled in, and its
hash in `src/pywapor/recipes/index.json`. `--replace` rewrites the latest
revision, which is only right before it is released.

A recipe is named `<level>-<model>`, with the model as in `pywapor.models`
(`L3-etlook`). The same model at the same level on other data or another grid
is a variant: it has `"variant": "10m"` in its file, and `-10m` at the end of
its name and of all its layers' (`L3-etlook-10m`, `L3-E-D-10m`). So no two
recipes make the same layer. `pywapor.recipe.check_index` checks this.

## Libraries

`tools/public_build.py` builds the sdist and wheel of a library from the list
of public files in its repository (`public.toml`), and fails when the result
names anything that is not on the list.

## Documentation

`./build_docs.sh` builds the documentation into `docs/_build/html`, which is
kept in the repository: the README, the API from the docstrings
(`docs/api.rst`) and the scripts in `examples` (`docs/examples.rst`). A new
public name or example has to be added to those two pages, and a test says so.

`python tools/draw_vocabulary.py` draws the diagram of projects, recipe sets,
plans and layers in `docs/images`. Its texts are in the script, which stops when
the names of the recipes or their layers are no longer the released ones.

## Releases

`./tag_release.sh [major|minor|patch|<version>]` builds the documentation as
the new version, commits it, tags, and pushes the branch and the tag. The tag
is what publishes to PyPI. `CHANGELOG.md` is updated with every release.

Start a release's section in the changelog, `## <version>`, with a paragraph of
one or two sentences on what it brings. The changelog is part of the description
on PyPI, and users of an older version are shown that paragraph
(`pywapor.updates`, at most 300 characters).
