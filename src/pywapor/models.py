"""The models the recipes run, to use on data of your own::

    model = pywapor.models.etlook.model("v2")
    fluxes = model.apply_to(ds, outputs=["daily_transpiration"], params={...})

``etlook`` (evaporation, transpiration and interception a day), ``se_root``
(relative root zone soil moisture at an overpass), ``quality`` (the quality
layers) and ``cfix`` (net primary production). ``names`` maps the names
pywapor 3 gave its variables to the ones used here.
"""


def __getattr__(name: str):
    if name == "names":
        import surflux.names

        return surflux.names
    if name in __all__:
        import surflux

        return getattr(surflux, name)
    raise AttributeError(f"module 'pywapor.models' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)


__all__ = ["etlook", "se_root", "quality", "cfix", "names"]
