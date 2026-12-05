#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
nominal="$stand/runs/go2-command-value-trial.52Nva0ZI"
freeze="$nominal/freeze"
analysis="$optical/analysis-freeze"
stage="$optical/parallel-render"
py="$stand/cache/jeplo-venv/bin/python"
exec > "$optical/run.log" 2>&1

(cd "$optical" && sha256sum --quiet -c preregistered.sha256)
(cd "$analysis" && sha256sum --quiet -c SHA256SUMS)
(cd "$freeze" && sha256sum --quiet -c SHA256SUMS)
cmp "$stage/plan.json" "$optical/plan.json"
cmp "$stage/render.json" "$optical/render.json"
test -s "$stage/verified-render.json"

for pid in "$@"; do
    if [[ -r "/proc/$pid/stat" ]]; then
        token=$(awk '{print $22}' "/proc/$pid/stat")
        printf 'Waiting for nominal study process %s (%s) before optical timing.\n' "$pid" "$token"
        while [[ -r "/proc/$pid/stat" ]] && [[ "$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null)" == "$token" ]]; do
            sleep 15
        done
    fi
done

for pidfile in "$stage/dataset-staging.pid" "$stage/tracking-stage/launcher.pid"; do
    if [[ ! -s "$pidfile" ]]; then continue; fi
    preparer=$(cat "$pidfile")
    if [[ -r "/proc/$preparer/stat" ]] && tr '\0' ' ' < "/proc/$preparer/cmdline" | rg -q 'stage-optical-(dataset|tracking)\.sh'; then
        token=$(awk '{print $22}' "/proc/$preparer/stat")
        printf 'Waiting for optical preparation process %s before optical timing.\n' "$preparer"
        while [[ -r "/proc/$preparer/stat" ]] && [[ "$(awk '{print $22}' "/proc/$preparer/stat" 2>/dev/null)" == "$token" ]]; do
            sleep 15
        done
    fi
done

test -s "$nominal/results/dataset-audit.json"
test ! -e "$optical/result.json"
"$py" -B - "$optical" "$nominal" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

optical, nominal = map(Path, sys.argv[1:]); stage = optical / 'parallel-render'

def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


plan = read(optical / 'plan.json')
receipt = read(stage / 'verified-render.json')
if digest(nominal / 'freeze/SHA256SUMS') != plan['original_manifest_sha256']:
    raise ValueError('The paired optical dataset references a different nominal freeze')
if digest(optical / 'render.json') != receipt['renderer_input_sha256']:
    raise ValueError('The prepared optical render used a different protocol')

locked = (optical / 'analysis-freeze/score-locked-optical.sh').read_bytes().splitlines(keepends=True)
start, stop = next(i for i, line in enumerate(locked) if b'"$src/paired_benchmark.py"' in line), next(
    i for i, line in enumerate(locked) if line.startswith(b'nvidia-smi '))
prefix = b''.join(locked[:stop])
if hashlib.sha256(prefix).hexdigest() != receipt['split_script_sha256'] or (stage / 'render-exact.sh').read_bytes() != prefix:
    raise ValueError('The prepared dataset was not rendered with the locked render block')
(stage / 'timing-track-exact.sh').write_bytes(b''.join(locked[:start] + locked[stop:]))

names = ('dataset', 'dataset-audit.json', 'event-pairs.json')
origins = {}
for name in names:
    source, target = stage / name, optical / name
    if source.exists() == target.exists():
        raise ValueError(f'Expected one prepared copy of {name}')
    origins[name] = source if source.exists() else target
manifest = origins['dataset'] / 'manifest.json'
audit = read(origins['dataset-audit.json'])
pairs = read(origins['event-pairs.json'])
if digest(manifest) != receipt['render_manifest_sha256'] or audit['clips'] != receipt['clips'] or audit['attrition']:
    raise ValueError('Prepared optical dataset does not match its verified receipt')
if pairs['total_events'] != len(pairs['pairs']) + len(pairs['without_eligible_donor']):
    raise ValueError('Prepared event inventory is incomplete')
availability = read(manifest)['clips']
if len(availability) != 144 or any(not (origins['dataset'] / row['clip']).is_file() for row in availability):
    raise ValueError('Prepared optical frame files are incomplete')
for name, source in origins.items():
    target = optical / name
    if source != target:
        source.rename(target)

tracking = stage / 'tracking-stage'
if (tracking / 'verified-tracks.json').is_file():
    verified = read(tracking / 'verified-tracks.json')
    track_begin = next(i for i, line in enumerate(locked) if b'"$src/evaluate_matched_commands.py"' in line)
    expected_script = b''.join(locked[:start] + locked[track_begin:])
    if ((tracking / 'track-exact.sh').read_bytes() != expected_script
            or hashlib.sha256(expected_script).hexdigest() != verified['track_script_sha256']
            or verified['render_manifest_sha256'] != digest(optical / 'dataset/manifest.json')
            or verified['event_pairs_sha256'] != digest(optical / 'event-pairs.json')
            or verified['track_result_sha256'] != digest(tracking / 'tracks.json')):
        raise ValueError('The prepared tracks do not match the locked script and inputs')
    destination = optical / 'tracks.json'
    if destination.is_file():
        if digest(destination) != verified['track_result_sha256']:
            raise ValueError('An existing optical track ledger differs from its verified prepared copy')
    else:
        destination.hardlink_to(tracking / 'tracks.json')
    (stage / 'timing-exact.sh').write_bytes(b''.join(locked[:start] + locked[stop:track_begin]))
    print('Using the verified prepared optical render and tracks. Starting the original timing commands.', flush=True)
else:
    print('Using the verified prepared optical render. Starting the original timing and tracking commands.', flush=True)
PY

image=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$freeze/provenance.json")
scoring="$stage/timing-track-exact.sh"
if [[ -s "$stage/tracking-stage/verified-tracks.json" ]]; then scoring="$stage/timing-exact.sh"; fi
env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock run --rm --init -i --pull=never \
    --network=none --gpus device=0 --shm-size=1g --name "sharpstep-optical-frozen-timing-$$" --user "$(id -u):$(id -g)" \
    -e PYTHONPATH=/freeze/source -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    --mount "type=bind,source=$freeze,target=/freeze,readonly" \
    --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
    --mount "type=bind,source=$analysis,target=/analysis,readonly" \
    --mount "type=bind,source=$optical,target=/results" \
    --entrypoint /bin/bash "$image" -s < "$scoring"
"$py" -B "$analysis/score_optical_headroom.py" \
    --experiment "$optical" --nominal "$nominal/results/dataset" --output "$optical/result.json"
