#!/usr/bin/env bash
#
# Tag a release, with its documentation.
#
# Usage: ./tag_release.sh [major|minor|patch]
#        ./tag_release.sh 4.0.0rc1          # that version itself: a pre-release (a1, b1, rc1) or any other
#
# Builds the docs as the new version (build_docs.sh), commits docs/_build/html
# when it changed, tags that commit and pushes the branch and the tag together:
# the branch push is what puts the docs on the website, the tag what releases
# to PyPI. Nothing is tagged when the docs do not build.
#
set -euo pipefail

BUMP="${1:-patch}"
cd "$(dirname "${BASH_SOURCE[0]}")"

# Get latest tag or start from v0.0.0
LATEST=$(git tag --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -1 || true)
VERSION="${LATEST:-v0.0.0}"
VERSION="${VERSION#v}"

IFS='.' read -r MAJOR MINOR PATCH <<< "$VERSION"

if [[ "$BUMP" =~ ^[0-9]+\.[0-9]+\.[0-9]+((a|b|rc)[0-9]+)?$ ]]; then
  NEW_VERSION="$BUMP"
else
  case "$BUMP" in
    major) MAJOR=$((MAJOR + 1)); MINOR=0; PATCH=0 ;;
    minor) MINOR=$((MINOR + 1)); PATCH=0 ;;
    patch) PATCH=$((PATCH + 1)) ;;
    *) echo "Usage: $0 [major|minor|patch|<version>]"; exit 1 ;;
  esac
  NEW_VERSION="${MAJOR}.${MINOR}.${PATCH}"
fi
NEW_TAG="v${NEW_VERSION}"
if git rev-parse --quiet --verify "refs/tags/${NEW_TAG}" > /dev/null; then
  echo "The tag $NEW_TAG exists already." >&2; exit 1
fi

BRANCH=$(git branch --show-current)
if [[ -z "$BRANCH" ]]; then
  echo "Not on a branch: check one out to release from." >&2; exit 1
fi
if ! git diff --quiet HEAD --; then
  echo "There are uncommitted changes: commit or stash them first." >&2; exit 1
fi

echo "Building the docs for $NEW_TAG"
if ! ./build_docs.sh --version "$NEW_VERSION"; then
  git checkout --quiet HEAD -- docs/_build/html 2>/dev/null || true
  echo "The docs do not build: nothing is tagged." >&2; exit 1
fi
git add --all docs/_build/html
if ! git diff --cached --quiet; then
  git commit --quiet -m "Docs for $NEW_TAG"
fi

echo "Tagging $NEW_TAG on $BRANCH"
git tag "$NEW_TAG"
if ! git push --atomic origin "$BRANCH" "$NEW_TAG"; then
  echo "The push failed; the tag and the docs commit are local only." >&2
  echo "Push again with:  git push --atomic origin $BRANCH $NEW_TAG" >&2
  echo "or take the tag back with:  git tag -d $NEW_TAG" >&2
  exit 1
fi
