#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    printf 'Usage: %s STAND FREEZE record|evaluate [OUTPUT_DIR]\n' "$0" >&2
    exit 2
fi
stand=$(cd -- "$1" && pwd -P)
frozen=$(cd -- "$2" && pwd -P)
plan="$frozen/plan.json"
(cd -- "$frozen" && sha256sum --quiet -c SHA256SUMS)
image=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$frozen/provenance.json")

case "$3" in
    record)
        cmp "$stand/record_exposure_runs.py" "$frozen/source/record_exposure_runs.py"
        cmp "$stand/run_exposure_recording.sh" "$frozen/source/run_exposure_recording.sh"
        python3 - "$stand" "$frozen" <<'PY'
import hashlib,json,sys
from pathlib import Path
s,f=map(Path,sys.argv[1:])
digest=hashlib.sha256((s/"assets/go2-rough/SHA256SUMS").read_bytes()).hexdigest()
assert digest==json.loads((f/"provenance.json").read_text())["robot_asset_manifest_sha256"]
PY
        mapfile -t records < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); [print(r["seed"],r["surface"],p["repeats_per_profile"]) for r in p["recordings"]]' "$plan")
        test "${#records[@]}" -gt 0
        shopt -s nullglob
        for record in "${records[@]}"; do
            read -r seed surface repeats <<< "$record"
            label="command-value-confirm-$surface-$seed"
            completed=("$stand/runs"/exposure-"$label".*/data/metadata.json)
            case "${#completed[@]}" in
                0) bash "$stand/run_exposure_recording.sh" "$image" "$label" "$repeats" "$seed" rough "$surface" --timed-maneuvers ;;
                1) printf 'Verified existing recording %s\n' "${completed[0]}" ;;
                *) printf 'Duplicate completed recordings for seed %s\n' "$seed" >&2; exit 1 ;;
            esac
        done
        ;;
    evaluate)
        test $# -eq 4
        mkdir -p -- "$4"
        output=$(cd -- "$4" && pwd -P)
        study=${frozen%/*}
        study=${study##*/}
        study=${study//[^a-zA-Z0-9_.-]/-}
        env -u DOCKER_HOST -u DOCKER_CONTEXT docker --host unix:///var/run/docker.sock run \
            --rm --init --pull=never --network=none --name "sharpstep-command-confirm-$study-$BASHPID" \
            --gpus device=0 --shm-size=1g --user "$(id -u):$(id -g)" \
            -e PYTHONPATH=/freeze/source -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
            -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
            --mount "type=bind,source=$frozen,target=/freeze,readonly" \
            --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
            --mount "type=bind,source=$output,target=/results" \
            --entrypoint /bin/bash "$image" /freeze/source/restoration/score_command_value_confirmation.sh
        ;;
    *) printf 'Unknown stage %s\n' "$3" >&2; exit 2 ;;
esac
