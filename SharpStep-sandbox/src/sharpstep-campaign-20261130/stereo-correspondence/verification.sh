#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
(cd .. && sha256sum -c stereo-correspondence/registration.sha256)
sha256sum -c freeze.sha256 spatial-registration.sha256
sha256sum *.py *.sh *.md *.json *.png > results.sha256
find scores observations spatial -type f -print0 | sort -z | xargs -0 sha256sum > payload.sha256
sha256sum -c results.sha256 >/dev/null
sha256sum -c payload.sha256 >/dev/null
