#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-$(mktemp -d)}
sha256sum --quiet -c four-control.sha256
sha256sum --quiet -c auxiliary.sha256
sha256sum --quiet -c final-code.sha256
bash reproduce.sh "$out"
bash four.sh "$out"
bash finalize_outputs.sh "$out"
for f in OVERVIEW.md common-four.json aggregate.json prefix.json receipt.json surfaces.json; do cmp "$f" "$out/$f"; done
for f in four/*.json; do cmp "$f" "$out/$f"; done
