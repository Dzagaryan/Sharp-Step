#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
original="$stand/runs/go2-command-value-trial.52Nva0ZI"
frozen="$original/freeze"
python="$stand/cache/jeplo-venv/bin/python"
exec > "$optical/run.log" 2>&1
(cd -- "$optical" && sha256sum --quiet -c preregistered.sha256)
(cd -- "$optical/analysis-freeze" && sha256sum --quiet -c SHA256SUMS)
(cd -- "$frozen" && sha256sum --quiet -c SHA256SUMS)
expected=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["original_manifest_sha256"])' "$optical/plan.json")
actual=$(sha256sum "$frozen/SHA256SUMS" | cut -d ' ' -f 1)
test "$actual" = "$expected"

for pid in "$@"; do
    if [[ -r "/proc/$pid/stat" ]]; then
        token=$(awk '{print $22}' "/proc/$pid/stat")
        printf 'Waiting for prior study process %s (%s)\n' "$pid" "$token"
        while [[ -r "/proc/$pid/stat" ]] && [[ "$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null)" == "$token" ]]; do
            sleep 15
        done
    fi
done
test -s "$original/results/dataset-audit.json"
test ! -e "$optical/dataset"
image=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$frozen/provenance.json")
docker=(env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock)
"${docker[@]}" run --rm --init --pull=never --network=none --gpus device=0 --shm-size=1g \
    --name "sharpstep-optical-confirm-${optical##*.}" --user "$(id -u):$(id -g)" \
    -e PYTHONPATH=/freeze/source -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    --mount "type=bind,source=$frozen,target=/freeze,readonly" \
    --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
    --mount "type=bind,source=$optical/analysis-freeze,target=/analysis,readonly" \
    --mount "type=bind,source=$optical,target=/results" \
    --entrypoint /bin/bash "$image" /analysis/score-locked-optical.sh
"$python" -B "$optical/analysis-freeze/score_optical_headroom.py" \
    --experiment "$optical" --nominal "$original/results/dataset" --output "$optical/result.json"
