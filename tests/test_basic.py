"""Import and version."""

import pywapor


def test_version():
    assert isinstance(pywapor.__version__, str) and pywapor.__version__


def test_public_names():
    for name in pywapor.__all__:
        assert hasattr(pywapor, name), name
