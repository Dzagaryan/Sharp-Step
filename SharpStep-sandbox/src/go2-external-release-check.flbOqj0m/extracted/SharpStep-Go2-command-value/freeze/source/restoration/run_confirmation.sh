#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    printf 'Usage: %s STAND FREEZE record|evaluate [OUTPUT_DIR]\n' "$0" >&2
    exit 2
fi
stand=$(cd -- "$1" && pwd -P)
frozen=$(cd -- "$2" && pwd -P)
stage=$3
plan="$frozen/source/restoration/confirmation_plan.json"
(cd -- "$frozen" && sha256sum -c --quiet SHA256SUMS)
image=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sim_image_id"])' "$frozen/development_provenance.json")

case "$stage" in
    record)
        cmp "$stand/record_exposure_runs.py" "$frozen/source/record_exposure_runs.py"
        cmp "$stand/run_exposure_recording.sh" "$frozen/source/run_exposure_recording.sh"
        mapfile -t records < <(python3 -c 'import json,sys; [print(x["seed"],x["surface"]) for x in json.load(open(sys.argv[1]))["recordings"]]' "$plan")
        test "${#records[@]}" -eq 9
        shopt -s nullglob
        for record in "${records[@]}"; do
            read -r seed surface <<< "$record"
            completed=("$stand/runs"/exposure-restoration-confirm-"$surface"-"$seed".*/data/metadata.json)
            case "${#completed[@]}" in
                0) bash "$stand/run_exposure_recording.sh" "$image" "restoration-confirm-$surface-$seed" 5 "$seed" rough "$surface" --timed-maneuvers ;;
                1) printf 'Verified existing recording %s\n' "${completed[0]}" ;;
                *) printf 'Duplicate completed recordings for seed %s\n' "$seed" >&2; exit 1 ;;
            esac
        done
        ;;
    evaluate)
        test $# -eq 4
        mkdir -p -- "$4"
        output=$(cd -- "$4" && pwd -P)
        docker run --rm --init --pull=never --network=none --name "sharpstep-holdout-${output##*.}" --gpus device=0 \
            -e PYTHONPATH=/freeze/source -e OPENBLAS_NUM_THREADS=1 \
            --mount "type=bind,source=$frozen,target=/freeze,readonly" \
            --mount "type=bind,source=$stand/runs,target=/recordings,readonly" \
            --mount "type=bind,source=$output,target=/results" \
            --entrypoint /bin/bash "$image" /freeze/source/restoration/score_confirmation.sh
        ;;
    *) printf 'Unknown stage %s\n' "$stage" >&2; exit 2 ;;
esac
