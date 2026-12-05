#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
stage="$optical/parallel-render"
nominal="$stand/runs/go2-command-value-trial.52Nva0ZI/results"
cd -- "$stand"
exec > "$stage/paired-input-audit.log" 2>&1
printf '%s\n' "$BASHPID" > "$stage/paired-input-audit.pid"

renderer=${1:?Expected renderer launcher PID}
token=$(awk '{print $22}' "/proc/$renderer/stat" 2>/dev/null || true)
while [[ ! -s "$stage/verified-render.json" ]]; do
    if [[ -z "$token" || ! -r "/proc/$renderer/stat" ]] || [[ "$(awk '{print $22}' "/proc/$renderer/stat" 2>/dev/null)" != "$token" ]]; then
        printf 'The renderer ended before producing a verified receipt.\n' >&2
        exit 3
    fi
    sleep 15
done

PYTHONPATH=restoration OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    nice -n 15 ionice -c3 "$stand/cache/jeplo-venv/bin/python" -B -u - "$nominal" "$stage" <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import json
import sys

import numpy as np

from package_command_value import sha256
from summarize_command_interventions import intervals

nominal, stage = map(Path, sys.argv[1:]); dataset = stage / 'dataset'

def read(path):
    return json.loads(path.read_text())

receipt = read(stage / 'verified-render.json')
manifest = read(dataset / 'manifest.json')
if sha256(dataset / 'manifest.json') != receipt['render_manifest_sha256']:
    raise ValueError('Wrong longer-shutter render manifest')
nominal_rows = {row['clip']: row for row in read(nominal / 'dataset-audit.json')['per_clip']}
optical_rows = {row['clip']: row for row in read(stage / 'dataset-audit.json')['per_clip']}
projection, quality = defaultdict(list), defaultdict(list)
old_projection, new_projection = [], []
for row in manifest['clips']:
    name = row['clip']
    original, longer = nominal_rows[name], optical_rows[name]
    if any(entry['seed'] != row['seed'] or entry['scene_seed'] != row['scene_seed'] for entry in (original, longer)):
        raise ValueError(f'Different trajectory or scene for {name}')
    with np.load(nominal / 'dataset' / name, allow_pickle=False) as a, np.load(dataset / name, allow_pickle=False) as b:
        for key in ('reference_s', 'target', 'depth'):
            np.testing.assert_array_equal(a[key], b[key], err_msg=f'{name} changed {key}')
        np.testing.assert_allclose(1000 * (b['frame_ready_s'] - a['frame_ready_s']), 6.5, atol=1e-9, rtol=0)
    pa, pb = (entry['p95_warp_displacement_px'] for entry in (original, longer))
    key = row['surface'], row['seed']
    projection[key].append(pb - pa)
    quality[key].append(original['combined']['input_psnr_db'] - longer['combined']['input_psnr_db'])
    old_projection.append(pa)
    new_projection.append(pb)

def signed_change(groups):
    rows = [(terrain, seed, mean(values), len(values)) for (terrain, seed), values in sorted(groups.items())]
    return intervals(rows)

proof = {'scope': 'Raw optical input verification only. Positive changes mean larger displacement or lower input PSNR at the longer shutter.',
         'exact_reference_rgb_depth_and_times': True, 'modeled_frame_readiness_difference_ms': 6.5,
         'clips': len(manifest['clips']), 'seeds': len(projection),
         'median_clip_p95_native_warp_px': {'nominal': median(old_projection), 'longer': median(new_projection)},
         'longer_minus_nominal_clip_p95_warp_px': signed_change(projection),
         'nominal_minus_longer_combined_input_psnr_db': signed_change(quality)}
(stage / 'paired-input-audit.json').write_text(json.dumps(proof, indent=2) + '\n')
print(f"Verified exact matching references for all {proof['clips']} optical clip pairs.", flush=True)
PY
