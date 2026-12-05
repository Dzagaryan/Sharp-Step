#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
stage="$optical/parallel-render"
cd -- "$stand"
exec > "$stage/dataset-staging.log" 2>&1
printf '%s\n' "$BASHPID" > "$stage/dataset-staging.pid"

renderer=${1:?Expected renderer launcher PID}
token=$(awk '{print $22}' "/proc/$renderer/stat" 2>/dev/null || true)
while [[ ! -s "$stage/verified-render.json" ]]; do
    if [[ -z "$token" || ! -r "/proc/$renderer/stat" ]] || [[ "$(awk '{print $22}' "/proc/$renderer/stat" 2>/dev/null)" != "$token" ]]; then
        printf 'The renderer ended before producing a verified receipt.\n' >&2
        exit 3
    fi
    sleep 15
done

PYTHONPATH=restoration OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$stand/cache/matplotlib" \
    nice -n 15 ionice -c3 "$stand/cache/jeplo-venv/bin/python" -B -u - "$optical" <<'PY'
from pathlib import Path
import sys

from package_command_value import make_archives, read, sha256
from package_optical_headroom import optical_data_jobs

optical = Path(sys.argv[1])
stage = optical / 'parallel-render'
receipt = read(stage / 'verified-render.json')
dataset = stage / 'dataset'
if not dataset.is_dir():
    dataset = optical / 'dataset'
manifest = read(dataset / 'manifest.json')
if (sha256(dataset / 'manifest.json') != receipt['render_manifest_sha256'] or manifest['smoke']
        or manifest['attrition'] or len(manifest['clips']) != receipt['clips']):
    raise ValueError('Optical data volumes must match the verified render inventory')
jobs = optical_data_jobs(manifest, dataset, 4_000_000_000)
print(f'Preparing {len(jobs)} optical data volumes covering {receipt["clips"]} clips.', flush=True)
make_archives(optical / 'dataset-stage', jobs, workers=2, resume=True)
PY
(cd "$optical/dataset-stage" && sha256sum --quiet -c SHA256SUMS)
printf 'Optical data volumes verified and ready to join the analysis release.\n'
