"""A run over days that a source has no data for stops before it orders or downloads anything."""

import logging

import pandas as pd
import pytest

import pywapor

from pywapor import Project, RecipeSet

from .conftest import BOX, OPTIONS
from .test_project import stub, stub_orders

#: First and last time of each source, by its class in the library behind ``pywapor.collect``: as of 16 Dec 2026.
HAS = {
    "EARTHSEARCH": ("2015-06-27", "2026-12-16"),
    "LAADS": ("2012-03-01", "2026-11-02"),
    "GEOS5_FP": ("2017-12-01", "2026-12-14 09:00"),
    "CDS_ERA5": ("1940-01-01", "2026-12-10"),
    "CDS_AGERA5": ("1979-01-01", "2026-12-08"),
    "IMERG": ("1998-01-01", "2026-12-14"),
    "LSASAF_MDIDSSF": ("2004-01-21", "2026-12-15"),
}


@pytest.fixture
def has(monkeypatch):
    from cubit import coverage

    dates = dict(HAS)

    def ask(cls, variable):
        found = dates[cls.__name__]
        if isinstance(found, Exception):
            raise found
        return tuple(map(pd.Timestamp, found))

    monkeypatch.setattr(coverage, "_ask", ask)
    return dates


@pytest.fixture
def made(folder, has):
    """``made(period, recipes)``: the project, what it ordered and what it built, neither for real."""
    def make(period, recipes="WaPOR3-L3-D"):
        project = Project(folder, BOX, period, options=OPTIONS)
        plan = project.load_recipe_set(recipes)
        ordered = []
        calls = stub(plan)
        stub_orders(plan, ordered)
        return project, ordered, calls
    return make


def test_a_period_before_the_sources(made):
    project, ordered, calls = made(["2010-01-01", "2010-01-10"])        # loading asks nothing
    with pytest.raises(pywapor.NoData) as raised:
        project.run()
    text = str(raised.value)
    assert not ordered and not calls
    assert "sentinel-2-aws.20m: has 2015-06-27 to 2026-12-16, needs 2009-11-02 to 2010-03-21" in text
    assert "geos5.fp: has 2017-12-01 to 2026-12-14 09:00, needs 2009-11-01 to 2010-03-23" in text
    assert "viirs.snpp: has 2012-03-01 to 2026-11-02" in text
    assert "imerg" not in text and "agera5" not in text and "era5" not in text
    assert text.count("sentinel-2-aws.20m") == text.count("geos5.fp") == 1     # a line a source, not a slot
    assert "periods within 2018-02-01 to 2026-08-20" in text
    assert "before and after it" not in text and "do not need them" not in text


@pytest.mark.parametrize("period, source", [
    (["2018-01-21", "2018-01-31"], "geos5.fp"),            # the 60 days before
    (["2026-08-21", "2026-08-31"], "viirs.snpp"),          # the 70 days after
])
def test_the_days_around_the_period_count(made, period, source):
    project, ordered, calls = made(period)
    with pytest.raises(pywapor.NoData) as raised:
        project.run()
    text = str(raised.value)
    assert not ordered and not calls
    assert "not for all the days read before and after it:\n  " + source in text
    assert "for the period itself" not in text
    assert "project.run('L3-QUAL-NDVI-D')" in text         # reads Sentinel-2 over the period alone
    project.run("L3-QUAL-NDVI-D")
    assert {stage.split('.')[0] for stage, _, _ in calls} == {"L3-ndvi_quality"}


@pytest.mark.parametrize("period", [["2018-02-01", "2018-02-10"], ["2026-08-11", "2026-08-20"]])
def test_the_periods_it_names_do_run(made, period):
    project, ordered, calls = made(period)
    project.run()
    assert ordered and calls


def test_the_climate_data_store_may_miss_days_after_the_period(made, has, caplog):
    for name in ("EARTHSEARCH", "LAADS", "GEOS5_FP"):
        has[name] = ("2000-01-01", "2030-01-01")
    has["CDS_ERA5"] = ("1940-01-01", "2025-02-15")
    project, ordered, calls = made(["2025-02-01", "2025-02-10"])
    with caplog.at_level(logging.WARNING):
        project.run()
    assert calls and "era5.single-levels-cds: has 1940-01-01 to 2025-02-15" in caplog.text

    has["CDS_ERA5"] = ("1940-01-01", "2025-02-05")         # days of the period itself
    from cubit import coverage
    coverage._ANSWERS.clear()
    calls.clear()
    with pytest.raises(pywapor.NoData, match="for the period itself"):
        project.run()
    assert not calls


def test_a_lookup_that_fails_does_not_stop_the_run(made, has, caplog):
    has["GEOS5_FP"] = ConnectionError("no route to host")
    project, ordered, calls = made(["2025-01-01", "2025-01-10"])
    project.run()
    assert calls and "could not be looked up (ConnectionError: no route to host)" in caplog.text


def test_only_what_the_layers_read_is_looked_at(made, has):
    has["LSASAF_MDIDSSF"] = ("2004-01-21", "2020-01-01")
    project, ordered, calls = made(["2025-01-01", "2025-01-10"])
    with pytest.raises(pywapor.NoData) as raised:
        project.run()
    assert "'L3-RSM-D'" in str(raised.value).splitlines()[-1]
    project.run("L3-RSM-D")                                # no radiation in it
    assert calls


def test_a_source_that_was_removed_is_not_looked_at(made, has):
    has["LSASAF_MDIDSSF"] = ("2004-01-21", "2020-01-01")
    project, ordered, calls = made(["2025-01-01", "2025-01-10"], RecipeSet.from_layers(["L3-T-D"]))
    project.plan.remove_slot("L3-etlook/daily/raw:msg.lsasaf-mdidssf")
    project.run()
    assert calls


def test_what_is_in_the_folder_needs_no_source(made, has, monkeypatch):
    project, ordered, calls = made(["2010-01-01", "2010-01-10"])
    for plan in project.plan._cubit.values():
        monkeypatch.setattr(plan, "is_cached", lambda label, **kwargs: True)
    project.run()
    assert calls


def test_the_log_of_the_run_has_the_message(made, folder):
    project, _, _ = made(["2010-01-01", "2010-01-10"])
    with pytest.raises(pywapor.NoData):
        project.run()
    (log,) = (folder / "logs").glob("*.log")
    assert "sentinel-2-aws.20m: has 2015-06-27" in log.read_text(encoding="utf8")
