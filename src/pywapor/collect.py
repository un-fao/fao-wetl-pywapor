"""The data sources, as lazy ``xarray`` datasets, downloaded when they are computed::

    ds = pywapor.collect.WAPOR3(["L3-AETI-D"], time_range=("2025-01-01", "2025-03-31"),
                                x_range=(37.25, 37.46), y_range=(-0.81, -0.60)).dataset
    pywapor.collect.login("lsasaf")          # enter and keep a login

``dir(pywapor.collect)`` lists the sources, and ``help(pywapor.collect.WAPOR3)``
says what one takes.
"""


def _sources():
    """The library behind this module, with its messages about a login naming ours."""
    import lazy_dino
    import lazy_dino.credentials

    lazy_dino.credentials.LOGIN_CALL = "pywapor.collect.login({provider!r})"
    return lazy_dino


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module 'pywapor.collect' has no attribute {name!r}")
    lazy_dino = _sources()
    if not hasattr(lazy_dino, name):
        raise AttributeError(f"module 'pywapor.collect' has no attribute {name!r}")
    return getattr(lazy_dino, name)


def __dir__():
    lazy_dino = _sources()
    return sorted(getattr(lazy_dino, "__all__", None) or (n for n in dir(lazy_dino) if not n.startswith("_")))
