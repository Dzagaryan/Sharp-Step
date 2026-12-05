#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/robotics/controlr-rsi-repro/venv/bin/python}
for proof in completed.sha256 registration.sha256 render-code.sha256 post-clock.sha256 scoring-corrected.sha256 statistical-code.sha256 routing-registration.sha256 routing-code.sha256 image-limit-registration.sha256 image-limit-corrected.sha256 dependencies.sha256 cache.sha256 scores.sha256; do
    sha256sum --quiet -c "$proof"
done
sed 's#  score.py$#  initial-code/score.py#' scoring.sha256 | sha256sum --quiet -c -
sed 's#  image_limit.py$#  initial-code/image_limit.py#' image-limit-code.sha256 | sha256sum --quiet -c -
if [[ ${1:-} == --repeat ]]; then
    replica=$(mktemp -d "${TMPDIR:-/tmp}/sharpstep-stream-repeat.XXXXXXXX")
    "$py" repeat.py --repeat "$replica"
fi
