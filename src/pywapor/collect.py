"""The data sources, as lazy ``xarray`` datasets, downloaded when they are computed::

    ds = pywapor.collect.WAPOR3(["L3-AETI-D"], time_range=("2025-01-01", "2025-03-31"),
                                x_range=(37.25, 37.46), y_range=(-0.81, -0.60)).dataset
    pywapor.collect.login("lsasaf")          # enter and keep a login

``dir(pywapor.collect)`` lists the sources, and ``help(pywapor.collect.WAPOR3)``
says what one takes.
"""


def __getattr__(name: str):
    import lazy_dino

    if name.startswith("_") or not hasattr(lazy_dino, name):
        raise AttributeError(f"module 'pywapor.collect' has no attribute {name!r}")
    return getattr(lazy_dino, name)


def __dir__():
    import lazy_dino

    return sorted(getattr(lazy_dino, "__all__", None) or (n for n in dir(lazy_dino) if not n.startswith("_")))
