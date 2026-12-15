"""pywapor: WaPOR's layers, made with lazy-dino, cubit and surflux::

    import pywapor

    project = pywapor.Project(folder, [xmin, ymin, xmax, ymax], ["2025-01-01", "2025-03-31"])
    project.load_plan(name="WaPOR-L3")
    project.run()
    project.open("L3-T-D")

``pywapor.plans()`` and ``pywapor.recipes()`` say what there is. A *recipe*
is how one or more layers are made (:mod:`pywapor.recipe`), a *plan* a set
of recipes (:class:`pywapor.Plan`), a *project* a plan over a box and a
period in a folder (:class:`pywapor.Project`). ``pywapor.collect`` reads the
sources themselves and ``pywapor.models`` holds the models.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pywapor")
except PackageNotFoundError:           # run from a checkout that is not installed
    __version__ = "4.0.0.dev0"

from . import collect, models
from .plan import Plan, PlanError
from .project import NotBuilt, Project
from .recipe import Recipe, RecipeError


def plans() -> dict[str, list[str]]:
    """The named plans, ``{plan: [recipe, ...]}``: what ``Plan.from_name`` takes."""
    from . import recipe

    return {name: list(members) for name, members in recipe.index()["plans"].items()}


def recipes() -> dict[str, dict]:
    """The recipes: ``{recipe: {"revisions", "latest", "level", "title", "layers", "reads", "sources", "logins"}}``.

    ``sources`` are the datasets the latest revision reads and ``logins``
    the accounts those need (lazy-dino's provider names, as
    ``pywapor.collect.login`` takes them).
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

    return cubit.browse(*folders, **kwargs)


__all__ = [
    "Plan", "Project", "Recipe", "PlanError", "RecipeError", "NotBuilt",
    "plans", "recipes", "browse", "collect", "models", "__version__",
]
