#!/bin/bash
# usage: release_prep.sh <worktree> <new version> [YYYY-MM-DD]  -- version bump + changelog heading, nothing is committed.
# Dry run: run it in a scratch `git worktree add` copy. Release (only on the user's go): see review/release_runbook.md.
set -euo pipefail
W=$1; V=$2; D=${3:-$(date +%F)}; cd "$W"
OLD=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)
[ "$OLD" != "$V" ] || { echo "already $V"; exit 1; }
sed -i "0,/^version = \"$OLD\"/s//version = \"$V\"/" pyproject.toml
for f in integrations/comfyui/pyproject.toml integrations/comfyui-commercial/pyproject.toml; do sed -i "0,/^version = \"$OLD\"/s//version = \"$V\"/" $f; done
sed -i "s/^version: $OLD/version: $V/" CITATION.cff
grep -q '^date-released' CITATION.cff && sed -i "s/^date-released:.*/date-released: '$D'/" CITATION.cff
sed -i "0,/^## Unreleased.*/s//## $V ($D)/" CHANGELOG.md
git diff --stat
