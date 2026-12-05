#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
nominal="$stand/runs/go2-command-value-trial.52Nva0ZI"
freeze="$nominal/freeze"
analysis="$optical/analysis-freeze"
stage="$optical/parallel-render"
output="$stage/tracking-stage"
py="$stand/cache/jeplo-venv/bin/python"
cd -- "$stand"
mkdir "$output"
mkdir "$output/dataset"
exec > "$output/run.log" 2>&1
printf '%s\n' "$BASHPID" > "$output/launcher.pid"

(cd "$optical" && sha256sum --quiet -c preregistered.sha256)
(cd "$analysis" && sha256sum --quiet -c SHA256SUMS)
(cd "$freeze" && sha256sum --quiet -c SHA256SUMS)
test -s "$stage/verified-render.json"
test -s "$stage/paired-input-audit.json"
test ! -e "$optical/tracks.json"
cp "$optical/plan.json" "$stage/event-pairs.json" "$output/"
"$py" -B - "$analysis" "$stage" "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

analysis, stage, output = map(Path, sys.argv[1:])
receipt = json.loads((stage / 'verified-render.json').read_text())
if hashlib.sha256((stage / 'dataset/manifest.json').read_bytes()).hexdigest() != receipt['render_manifest_sha256']:
    raise ValueError('Tracking input differs from the verified render')
script = (analysis / 'score-locked-optical.sh').read_bytes().splitlines(keepends=True)
render_begin = next(i for i, line in enumerate(script) if b'"$src/paired_benchmark.py"' in line)
track_begin = next(i for i, line in enumerate(script) if b'"$src/evaluate_matched_commands.py"' in line)
(output / 'track-exact.sh').write_bytes(b''.join(script[:render_begin] + script[track_begin:]))
PY

image=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$freeze/provenance.json")
env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock run --rm --init -i --pull=never \
    --network=none --gpus device=0 --shm-size=1g --name "sharpstep-optical-parallel-tracking-$$" --user "$(id -u):$(id -g)" \
    -e PYTHONPATH=/freeze/source -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    --mount "type=bind,source=$freeze,target=/freeze,readonly" \
    --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
    --mount "type=bind,source=$analysis,target=/analysis,readonly" \
    --mount "type=bind,source=$output,target=/results" \
    --mount "type=bind,source=$stage/dataset,target=/results/dataset,readonly" \
    --entrypoint /bin/bash "$image" -s < "$output/track-exact.sh"

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B restoration/summarize_command_interventions.py \
    --metrics "$output/tracks.json" --output "$output/summary.json"
"$py" -B - "$nominal" "$stage" "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

nominal, stage, output = map(Path, sys.argv[1:])

def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


case = '10Hz_20ms-wait0'
left, right = read(nominal / 'results/joint-controls.json'), read(output / 'tracks.json')
if left['checkpoint_sha256'] != right['checkpoint_sha256'] or left['stance_clock'] != right['stance_clock']:
    raise ValueError('The optical track stage changed shared RGB weights or stance delivery')
manifest = read(stage / 'dataset/manifest.json')
expected = {row['clip'] for row in manifest['clips']}
windows = right['cases'][case]['windows']
if {row['clip'] for row in windows} != expected or len(windows) != 288 or right['split'] != 'confirmation':
    raise ValueError('The prepared optical track stage did not score all planned windows')
if set(right['tracking']['oracle_seeds']) != {row['seed'] for row in manifest['clips']}:
    raise ValueError('Prepared exact-pose tracking does not include every independent seed')

def eligible(metrics):
    return {(row['clip'], row['maneuver'], track['first_frame']): track['sharp_trackable']
            for row in metrics['cases'][case]['windows'] if row['clip'] in expected for track in row['near_tracks']}


tracks = eligible(right)
if tracks != eligible(left):
    raise ValueError('The restored-output comparison changed sharp reference eligibility between shutter settings')
receipt = {'scope': 'Actual preregistered optical tracking and exact-pose branches. Timing is a separate later stage.',
           'clips': len(expected), 'windows': len(windows), 'seeds': len(right['tracking']['oracle_seeds']),
           'sharp_trackable_points': sum(tracks.values()), 'shared_image_checkpoint_sha256': right['checkpoint_sha256'],
           'render_manifest_sha256': digest(stage / 'dataset/manifest.json'),
           'event_pairs_sha256': digest(output / 'event-pairs.json'),
           'track_script_sha256': digest(output / 'track-exact.sh'), 'track_result_sha256': digest(output / 'tracks.json')}
(output / 'verified-tracks.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(f"Verified all {receipt['windows']} windows and matched {receipt['sharp_trackable_points']} sharp-reference tracks.", flush=True)
PY
