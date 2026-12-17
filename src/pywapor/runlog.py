"""The log of a run: ``<folder>/logs/<when it started>_<process>.log``, one file a run.

:meth:`pywapor.Project.run` writes it, always: what the run was asked for and
on what machine, every step as it starts and ends, every warning, and every
error in full. It is the file to send along with a question about a run that
went wrong. The last :data:`KEEP` are kept.

What is printed while a run goes is left as it was. The file holds more than
that (cubit tells the full error only at the debug level), so for the length
of the run the libraries' records pass through here, and only those that would
have been printed go on to the handlers that were there (:class:`_Tap`).

The file is made to be passed on: logins and what looks like one are masked,
and the home folder is written as ``~`` (:func:`mask`). A log that cannot be
written is a warning, and never stops a run.
"""

from __future__ import annotations

import datetime
import faulthandler
import logging
import os
import platform
import re
import sys
import sysconfig
import threading
import urllib.parse
import warnings

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

log = logging.getLogger(__name__)

FOLDER = "logs"
#: Files kept in a project folder, the one being written included.
KEEP = 20
_NAME = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d_\d+(-\d+)?\.log")

#: The libraries a run goes through, and the level each is asked to speak at
#: for the file. ``None`` is left as it is: those narrate every request.
_LOGGERS = {
    "pywapor": logging.INFO, "cubit": logging.DEBUG, "lazy_dino": None, "surflux": None,
    "xr_utils": None, "xr_whittaker": None, "xr_dms": None, "xr_weiss": None, "xr_kappamask": None,
}


# -- what may not be in the file -----------------------------------------------------

MASK = "***"
_PATTERNS = (
    # https://user:password@host
    (re.compile(r"(://)[^/\s:@]+:[^/\s@]+@"), rf"\1{MASK}@"),
    # a JSON web token, such as Earthdata's
    (re.compile(r"\beyJ[\w-]+\.[\w-]+(?:\.[\w-]*)?"), MASK),
    (re.compile(r"(?i)\b(Bearer|Basic)\s+[\w.~+/=-]{8,}"), rf"\1 {MASK}"),
    # token=..., "password": "...", X-Amz-Signature=..., secret_key: ...
    (re.compile(r"""(?ix)
        ((?:token|password|passwd|secret|signature|credential|api[_-]?key|access[_-]?key(?:[_-]?id)?|secret[_-]?key)
         ["']? \s* [=:] \s* ["']?)
        (?!\*\*\*) [^\s"'&,;)}\]]+"""), rf"\1{MASK}"),
    (re.compile(r"(?i)([?&]key=)[^\s\"'&]+"), rf"\1{MASK}"),
)


def _logins() -> set[str]:
    """Every login there is on this machine for the data sources: kept in the file, or in the environment."""
    from lazy_dino.credentials import PROVIDERS, CredentialStore

    kept = CredentialStore()._read_file()
    found = set()
    for name, provider in PROVIDERS.items():
        stored = kept.get(name) or {}
        for field in provider.fields:
            least = 4 if field.secret else 6 if field.key == "username" else None
            if least is None:
                continue
            for value in (stored.get(field.key), os.environ.get(provider.env.get(field.key, ""))):
                if value and len(str(value)) >= least:
                    found.add(str(value))
    return found


def mask(text: str, logins: set[str] | None = None) -> str:
    """``text`` without logins, and with the home folder as ``~``."""
    values = _logins() if logins is None else logins
    written = {form for value in values
               for form in (value, urllib.parse.quote(value, safe=""), urllib.parse.quote_plus(value), repr(value)[1:-1])}
    for value in sorted(written, key=len, reverse=True):
        text = text.replace(value, MASK)
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    home = os.path.expanduser("~")
    if len(home) > 3:
        for form in {home.replace("\\", "\\\\"), home, home.replace("\\", "/")}:
            text = re.sub(re.escape(form) + r"(?!\w)", "~", text)
    return text


class _Masked(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return mask(super().format(record))


# -- the file ------------------------------------------------------------------------

class _File(logging.FileHandler):
    """The log file. Takes INFO and up, and below that only what carries an error."""

    def __init__(self, path: str) -> None:
        super().__init__(path, mode="x", encoding="utf8")
        self.broken = False
        self.setFormatter(_Masked("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))

    def filter(self, record: logging.LogRecord):
        if self.broken or (record.levelno < logging.INFO and not record.exc_info):
            return False
        return super().filter(record)

    def handleError(self, record: logging.LogRecord) -> None:
        """A disk that is full, say: give up on the file, and go on with the run."""
        if not self.broken:
            self.broken = True
            log.warning("the log of this run stops here, it cannot be written: %s", sys.exc_info()[1])

    def say(self, level: int, text: str, exc_info: Any = None) -> None:
        """Write to the file alone."""
        self.handle(logging.LogRecord(__name__, level, __file__, 0, text, None, exc_info))

    def close(self) -> None:
        try:
            super().close()
        except OSError:
            pass


class _Forward(logging.Handler):
    """Hand a library's record on to the root logger, if it would have got there without us."""

    def __init__(self, tap: "_Tap") -> None:
        super().__init__()
        self._tap = tap

    def emit(self, record: logging.LogRecord) -> None:
        root = logging.getLogger()
        if self._tap.shown(record) and (root.handlers or not self._tap.handlers):
            root.callHandlers(record)          # without handlers there: Python's own, warnings to stderr


class _Tap:
    """One library's logger, opened up for the file and unchanged for everyone else."""

    def __init__(self, name: str, level: int | None) -> None:
        self.logger = logging.getLogger(name)
        self.level = self.logger.level
        self.propagate = self.logger.propagate
        self.handlers = list(self.logger.handlers)
        self._forward = _Forward(self)
        self._lowered = None
        for handler in self.handlers:
            handler.addFilter(self.shown)
        if self.propagate:
            self.logger.addHandler(self._forward)
            self.logger.propagate = False
        if level is not None and self.logger.getEffectiveLevel() > level:
            self._lowered = level
            self.logger.setLevel(level)

    def shown(self, record: logging.LogRecord) -> bool:
        """Whether ``record`` would have been made with the logger as it was."""
        if self._lowered is None:
            return True
        name = record.name
        if name != self.logger.name and not name.startswith(self.logger.name + "."):
            return True                        # a handler shared with another logger
        while name != self.logger.name:        # a level set further down is the one that counts
            if logging.getLogger(name).level:
                return True
            name = name.rpartition(".")[0]
        return record.levelno >= (self.level or logging.getLogger().level)

    def undo(self) -> None:
        if self._lowered is not None and self.logger.level == self._lowered:
            self.logger.setLevel(self.level)
        if self.propagate:
            self.logger.removeHandler(self._forward)
            self.logger.propagate = True
        for handler in self.handlers:
            handler.removeFilter(self.shown)


#: The taps are the process's, shared by the runs that go at the same time.
_lock = threading.RLock()
_taps: list[_Tap] = []
_files: list[_File] = []
_showwarning: Any = None


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    if file is None:
        for handler in list(_files):
            handler.say(logging.WARNING, f"{category.__name__}: {message} ({filename}:{lineno})")
    _showwarning(message, category, filename, lineno, file, line)


def _attach(handler: _File) -> None:
    global _showwarning
    with _lock:
        if not _files:
            _taps.extend(_Tap(name, level) for name, level in _LOGGERS.items())
            if warnings.showwarning is not _show_warning:
                _showwarning = warnings.showwarning
                warnings.showwarning = _show_warning
        _files.append(handler)
        for tap in _taps:
            tap.logger.addHandler(handler)


def _detach(handler: _File) -> None:
    with _lock:
        _files.remove(handler)
        for tap in _taps:
            tap.logger.removeHandler(handler)
        if not _files:
            while _taps:
                _taps.pop().undo()
            if warnings.showwarning is _show_warning:
                warnings.showwarning = _showwarning


# -- a run ---------------------------------------------------------------------------

def _open(folder: str) -> _File:
    logs = os.path.join(folder, FOLDER)
    os.makedirs(logs, exist_ok=True)
    stem = os.path.join(logs, f"{datetime.datetime.now():%Y-%m-%dT%H-%M-%S}_{os.getpid()}")
    for n in range(100):
        try:
            return _File(f"{stem}-{n}.log" if n else f"{stem}.log")
        except FileExistsError:
            continue
    raise FileExistsError(stem)


def _tidy(folder: str) -> None:
    """Delete the oldest logs, down to :data:`KEEP`. Only files that have a log's name."""
    logs = os.path.join(folder, FOLDER)
    paths = [os.path.join(logs, name) for name in os.listdir(logs) if _NAME.fullmatch(name)]
    in_use = {handler.baseFilename for handler in _files}
    for path in sorted(paths, key=os.path.getmtime, reverse=True)[KEEP:]:
        if path not in in_use:
            try:
                os.remove(path)
            except OSError:                    # open in another session, on Windows
                pass


def _versions() -> str:
    from importlib.metadata import PackageNotFoundError, requires, version

    from . import __version__

    names = ["lazy_dino", "xr-cubit", "surflux"]
    try:
        names = [re.match(r"[\w.-]+", line)[0] for line in requires("pywapor") or [] if "extra ==" not in line]
    except PackageNotFoundError:               # run from a checkout
        pass
    said = [f"pywapor {__version__}"]
    for name in [*names, "gdal", "rasterio", "numpy", "xarray", "dask", "zarr"]:
        try:
            said.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            said.append(f"{name} not found")
    return ", ".join(said)


def _header(about: Mapping[str, Any]) -> str:
    lines = {
        "versions": _versions(),
        "python": f"{platform.python_version()} ({sysconfig.get_platform()}), {sys.executable}",
        "machine": f"{platform.platform()}, {platform.machine()}, {os.cpu_count()} cores",
        **about,
    }
    return "a run of pywapor\n" + "\n".join(f"    {name}: {value}" for name, value in lines.items())


@contextmanager
def writing(folder: str, about: Mapping[str, Any]) -> Iterator[str | None]:
    """Write the log of what happens in this block; the file's path, or ``None`` where it cannot be written.

    An error that leaves the block is written in full and goes on, with a note
    that says where the log is. ``about`` is what the file starts with.
    """
    handler = None
    try:
        handler = _open(folder)
        handler.say(logging.INFO, _header(about))
        _attach(handler)
        _tidy(folder)
    except Exception as error:
        log.warning("no log of this run: %s", error)
        if handler is None:
            yield None
            return
    path = handler.baseFilename
    # A crash of the process itself (a library's, not Python's) is written by Python, unless someone has that already.
    crashes = not faulthandler.is_enabled()
    if crashes:
        try:
            faulthandler.enable(handler.stream)
        except Exception:
            crashes = False
    try:
        yield path
    except BaseException as error:
        handler.say(logging.ERROR, "the run stopped", (type(error), error, error.__traceback__))
        if isinstance(error, Exception):
            error.add_note(f"The log of this run: {path}")
        raise
    finally:
        if crashes:
            faulthandler.disable()
        if handler in _files:
            _detach(handler)
        handler.close()
