#!/usr/bin/env bash
#
# Build the HTML documentation into docs/_build/html.
#
# Usage:
#   ./build_docs.sh                    # build, as the version the checkout has
#   ./build_docs.sh --version 4.0.0    # build as that version (tag_release.sh does this)
#   ./build_docs.sh --open             # and open the result in the browser
#
# The first run makes docs/.venv with Sphinx in it (docs/requirements.txt);
# PYTHON says which python makes it (default: python3). pywapor's libraries
# are not needed: the package is read from src/ and imports none of them at
# load. A warning fails the build.
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCS="${ROOT}/docs"
VENV="${DOCS}/.venv"
OPEN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version) export PYWAPOR_DOCS_VERSION="${2:?--version needs a value}"; shift 2 ;;
        --open)    OPEN=1; shift ;;
        -h|--help) sed -n '2,/^$/ s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)         echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -x "${VENV}/bin/python" ]]; then
    echo "==> Making ${VENV}"
    "${PYTHON:-python3}" -m venv "${VENV}"
fi
if [[ ! -f "${VENV}/installed" || "${DOCS}/requirements.txt" -nt "${VENV}/installed" ]]; then
    "${VENV}/bin/python" -m pip install --quiet --upgrade pip
    "${VENV}/bin/python" -m pip install --quiet -r "${DOCS}/requirements.txt"
    touch "${VENV}/installed"
fi

# From scratch each time: a page that is gone from the sources is gone from the
# result, and a warning is given again (Sphinx's cache would give it only once,
# so a second try of a build that failed would pass).
rm -rf "${DOCS}/_build/html" "${DOCS}/_build/doctrees"
"${VENV}/bin/python" -m sphinx -b html -W --keep-going -q \
    -d "${DOCS}/_build/doctrees" "${DOCS}" "${DOCS}/_build/html"
# Sphinx's own record of the build, of no use to a reader.
rm -f "${DOCS}/_build/html/.buildinfo"

echo "==> ${DOCS}/_build/html/index.html"
if [[ "${OPEN}" -eq 1 ]]; then
    open "${DOCS}/_build/html/index.html" 2>/dev/null || xdg-open "${DOCS}/_build/html/index.html"
fi
