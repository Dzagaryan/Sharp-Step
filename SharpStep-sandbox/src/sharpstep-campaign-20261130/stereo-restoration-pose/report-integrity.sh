#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c freeze.sha256
sha256sum -c external.sha256
sha256sum -c mechanism-registration.sha256
sha256sum -c fallback-registration.sha256
(cd .. && sha256sum -c stereo-restoration-pose/registration.sha256)
sha256sum *.md *.py *.sh *.json *.png > results.sha256
find captures records mechanism -type f -print0 | sort -z | xargs -0 sha256sum > payload.sha256
sha256sum -c results.sha256 >/dev/null
sha256sum -c payload.sha256 >/dev/null
