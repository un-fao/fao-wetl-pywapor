"""The log of a run: what is in it, what is not, and that nothing else changes for it."""

import json
import logging
import os
import subprocess
import sys
import warnings

import pytest

from pywapor import RecipeSet, RecipeSetError, runlog

from .test_project import stub


@pytest.fixture(autouse=True)
def no_logins(monkeypatch, tmp_path):
    """No test reads this machine's logins."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("LAADS_TOKEN", "ECMWF_DATASTORES_KEY", "CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY",
                 "LSASAF_USERNAME", "LSASAF_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def plan(project):
    return project.load_recipe_set(RecipeSet.from_layers(["L3-T-D"]))


def logs(folder):
    return sorted((folder / "logs").glob("*.log"))


def state():
    return [(logging.getLogger(n).level, logging.getLogger(n).propagate, list(logging.getLogger(n).handlers))
            for n in runlog._LOGGERS] + [warnings.showwarning]


def failing(plan, error):
    """Have the run's first stage lose a slot the way cubit does, its own method included."""
    stub(plan)
    made = plan._cubit["L3-etlook.dekads"]
    stubbed = made.materialize

    def materialize(*labels, **kwargs):
        out = stubbed(*labels, **kwargs)
        logging.getLogger("cubit.plan").info("raw:imerg building")
        try:
            raise error
        except Exception as exc:
            label = next(iter(made.stages))
            made.record_failure(label, exc)
            out.failed[label] = made.failed[label]
        return out

    made.materialize = materialize


def test_a_run_leaves_a_log(project, plan, folder):
    stub(plan)
    before = state()
    result = project.run()
    assert state() == before
    [path] = logs(folder)
    assert result.log == str(path) and runlog._NAME.fullmatch(path.name)
    text = path.read_text(encoding="utf8")
    for said in ("versions: pywapor", "numpy", "python:", "2025-01-01 to 2025-01-20", "L3-etlook@1", "layers built"):
        assert said in text
    assert "details" not in repr(result)


def test_a_failure_is_in_the_log_in_full_and_in_the_window_as_before(project, plan, folder, capsys, caplog):
    failing(plan, RuntimeError("the server said no"))
    result = project.run()
    text = logs(folder)[0].read_text(encoding="utf8")
    assert "raw:imerg building" in text and "FAILED -- RuntimeError: the server said no" in text
    assert "Traceback (most recent call last)" in text and "in materialize" in text
    assert f"details: {result.log}" in repr(result)
    # what reaches the root logger's handlers: warnings and up, as without a log, and where the details are
    assert "raw:imerg building" not in caplog.text and "Traceback" not in caplog.text
    assert [r.levelname for r in caplog.records] == ["ERROR", "WARNING"]
    assert "FAILED" in caplog.messages[0] and result.log in caplog.messages[1]


@pytest.mark.parametrize("setup", ["", "logging.basicConfig()", "logging.getLogger('cubit').addHandler(logging.StreamHandler())",
                                   "logging.basicConfig(level='INFO')", "logging.getLogger('cubit.plan').setLevel('ERROR')"])
def test_the_window_is_the_same_with_a_log(tmp_path, setup):
    """In a process of its own, as pytest has handlers on the root logger: with and without the log."""
    script = f"""
import logging, sys, warnings
from pywapor import runlog
{setup}
log = logging.getLogger("cubit.plan")
def go():
    log.debug("a debug"); log.info("an info"); log.warning("a warning"); log.error("an error")
    logging.getLogger("lazy_dino.x").warning("lazy"); logging.getLogger("other").warning("other")
if sys.argv[1] == "log":
    with runlog.writing({str(tmp_path / 'f')!r}, {{}}):
        go()
go()
if sys.argv[1] == "plain":
    go()
"""
    said = [subprocess.run([sys.executable, "-c", script, how], capture_output=True, text=True, check=True).stderr
            for how in ("log", "plain")]
    assert said[0] == said[1] and "an error" in said[0]


def test_an_error_that_stops_the_run(project, plan, folder):
    def materialize(*labels, **kwargs):
        raise MemoryError("8 GB asked")

    stub(plan)
    plan._cubit["L3-etlook.dekads"].materialize = materialize
    before = state()
    with pytest.raises(MemoryError) as caught:
        project.run()
    assert state() == before
    [path] = logs(folder)
    assert str(path) in caught.value.__notes__[0]
    assert "the run stopped" in path.read_text(encoding="utf8") and "MemoryError: 8 GB asked" in path.read_text(encoding="utf8")


def test_warnings_are_in_the_log_and_still_shown(folder):
    with pytest.warns(UserWarning, match="look out"):
        with runlog.writing(str(folder), {}):
            warnings.warn("look out")
    assert "UserWarning: look out" in logs(folder)[0].read_text(encoding="utf8")


def test_logins_are_not_in_the_log(project, plan, folder, monkeypatch, tmp_path):
    store = tmp_path / "config" / "lazy_dino"
    store.mkdir(parents=True)
    (store / "credentials.json").write_text(json.dumps({
        "lsasaf": {"username": "jane.doe", "password": "p@ss w/rd"}, "cds": {"key": "1234-abcd-5678"}}))
    monkeypatch.setenv("LAADS_TOKEN", "a-token-in-the-environment")
    failing(plan, RuntimeError(
        "GET https://jane.doe:p%40ss%20w%2Frd@host/x?user=jane.doe with 1234-abcd-5678, p@ss w/rd, "
        "a-token-in-the-environment"))
    project.run()
    text = logs(folder)[0].read_text(encoding="utf8")
    assert "GET https://" in text
    for secret in ("jane.doe", "p@ss", "p%40ss", "1234-abcd", "a-token-in"):
        assert secret not in text


@pytest.mark.parametrize("text, secret", [
    ("https://host/a?token=abc123&x=1", "abc123"),
    ("https://host/a?x=1&X-Amz-Signature=deadbeef", "deadbeef"),
    ("https://host/a?X-Amz-Credential=AKIA99", "AKIA99"),
    ("https://me:hunter2@host/a", "hunter2"),
    ("{'Authorization': 'Bearer abcdefgh.123'}", "abcdefgh"),
    ('{"password": "hunter2"}', "hunter2"),
    ("a token eyJhbGciOi.eyJzdWIi.c2ln here", "eyJzdWIi"),
])
def test_what_looks_like_a_login_is_masked(text, secret):
    assert secret not in runlog.mask(text, set())
    assert runlog.MASK in runlog.mask(text, set())


def test_ordinary_text_is_left_alone(monkeypatch):
    monkeypatch.setattr(os.path, "expanduser", lambda _: "/Users/ann")
    text = "raw:imerg built in 3.0s -> /data/raw/x.zarr (4 MB), https://host/a?start=2025-01-01"
    assert runlog.mask(text, set()) == text
    assert runlog.mask("/Users/ann/x and /Users/anna/x", set()) == "~/x and /Users/anna/x"
    monkeypatch.setattr(os.path, "expanduser", lambda _: "C:\\Users\\ann")
    assert runlog.mask(r"C:\Users\ann\x, 'C:\\Users\\ann\\x', C:/Users/ann/x", set()) == r"~\x, '~\\x', ~/x"


def test_a_log_that_cannot_be_made_does_not_stop_a_run(project, plan, folder, caplog):
    stub(plan)
    folder.mkdir(exist_ok=True)
    (folder / "logs").write_text("a file where the folder should be")
    assert project.run().log is None
    assert "no log of this run" in caplog.text


def test_a_log_that_breaks_off_does_not_stop_a_run(folder, caplog, monkeypatch):
    with runlog.writing(str(folder), {}):
        monkeypatch.setattr(runlog, "mask", lambda text: (_ for _ in ()).throw(OSError("No space left on device")))
        logging.getLogger("cubit").warning("one")
        logging.getLogger("cubit").warning("two")
    assert [r.message for r in caplog.records if "No space left" in r.message] == [
        "the log of this run stops here, it cannot be written: No space left on device"]
    assert {"one", "two"} <= set(caplog.messages)


def test_the_last_logs_are_kept(folder):
    (folder / "logs").mkdir(parents=True)
    (folder / "logs" / "mine.log").write_text("not ours")
    for n in range(25):
        old = folder / "logs" / f"2025-01-01T00-00-{n:02d}_1.log"
        old.write_text("")
        os.utime(old, (n, n))
    with runlog.writing(str(folder), {}) as path:
        pass
    names = [p.name for p in logs(folder)]
    assert "mine.log" in names and os.path.basename(path) in names and len(names) == runlog.KEEP + 1
    assert "2025-01-01T00-00-05_1.log" not in names and "2025-01-01T00-00-24_1.log" in names


def test_two_runs_at_once(folder):
    before = state()
    first, second = runlog.writing(str(folder), {}), runlog.writing(str(folder), {})
    a, b = first.__enter__(), second.__enter__()
    assert a != b
    first.__exit__(None, None, None)
    logging.getLogger("cubit").info("still here")
    second.__exit__(None, None, None)
    assert state() == before
    assert "still here" in open(b, encoding="utf8").read() and "still here" not in open(a, encoding="utf8").read()


def test_a_layer_there_is_not_makes_no_log(project, plan, folder):
    with pytest.raises(RecipeSetError):
        project.run("L2-T-D")
    assert logs(folder) == []
