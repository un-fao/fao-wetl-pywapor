"""pywapor: WaPOR's layers, for an area and a period of your choice::

    import pywapor

    project = pywapor.Project(folder, [xmin, ymin, xmax, ymax], ["2025-01-01", "2025-03-31"])
    project.load_recipe_set("WaPOR3-L3-D")
    project.run()
    project.open("L3-T-D")

``pywapor.recipe_sets()`` and ``pywapor.recipes()`` say what there is. A
*recipe* runs a model on chosen data and makes one or more layers
(:mod:`pywapor.recipe`), a *recipe set* holds recipes
(:class:`pywapor.RecipeSet`), and a *project* (:class:`pywapor.Project`) makes
a *plan* of them, for a box and a period (:class:`pywapor.Plan`). ``pywapor.collect`` reads the
sources themselves and ``pywapor.models`` holds the models.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pywapor")
except PackageNotFoundError:           # run from a checkout that is not installed
    __version__ = "4.0.0.dev0"

from . import collect, models
from .plan import NoData, Plan, PlanError
from .project import NotBuilt, Project
from .recipe import Recipe, RecipeError
from .recipe_set import RecipeSet, RecipeSetError


def recipe_sets() -> dict[str, list[str]]:
    """The named recipe sets, ``{name: [recipe, ...]}``: what ``Project.load_recipe_set`` takes."""
    from . import recipe

    return {name: list(members) for name, members in recipe.index()["recipe_sets"].items()}


def recipes() -> dict[str, dict]:
    """The recipes: ``{recipe: {"revisions", "latest", "level", "model", "title", "layers", "reads", "sources", "logins"}}``.

    ``sources`` are the datasets the latest revision reads and ``logins``
    the accounts those need, by the names ``pywapor.collect.login`` takes.
    """
    from . import recipe

    out = {}
    for name, entry in recipe.index()["recipes"].items():
        latest = recipe.latest(name)
        info = entry["revisions"][str(latest)]
        out[name] = {
            "revisions": recipe.revisions(name),
            "latest": latest,
            "level": entry["level"],
            "model": entry["model"],
            "title": entry.get("title", ""),
            "layers": list(entry["layers"]),
            "reads": recipe.reads_of(name, latest),
            "sources": list(info.get("sources", ())),
            "logins": list(info.get("logins", ())),
        }
    return out


def browse(*folders, **kwargs):
    """A page over what is in project folders: their stores by area and period, and the runs that made them.

    Any number of folders, whatever projects were run in them. Takes
    ``port``, ``host`` and ``open_browser``; prints its address.
    """
    import cubit

    return cubit.browse(*folders, **{"name": "pywapor", **kwargs})


__all__ = [
    "Project", "RecipeSet", "Recipe", "Plan", "NotBuilt", "NoData", "RecipeSetError", "RecipeError", "PlanError",
    "recipe_sets", "recipes", "browse", "collect", "models", "__version__",
]
