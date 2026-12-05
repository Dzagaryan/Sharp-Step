#!/usr/bin/env bash
set -euo pipefail

trial=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$trial/../.." && pwd -P)
cd -- "$stand"
pipeline_pid=${1:?Expected PID of the live study process}
if [[ ! -r "/proc/$pipeline_pid/cmdline" ]] ||
    ! tr '\0' ' ' < "/proc/$pipeline_pid/cmdline" | rg -q -F "${trial##*/}"; then
    printf 'The identified confirmation pipeline is no longer the active process\n' >&2
    exit 2
fi

exec > "$trial/postprocess.log" 2>&1
started=$(awk '{print $22}' "/proc/$pipeline_pid/stat")
printf 'Waiting for confirmation process %s with start token %s\n' "$pipeline_pid" "$started"
while [[ -r "/proc/$pipeline_pid/stat" ]] && [[ "$(awk '{print $22}' "/proc/$pipeline_pid/stat" 2>/dev/null)" == "$started" ]]; do
    sleep 15
done

printf 'Confirmation process exited. Checking required artifacts.\n'
test -s "$trial/results/headroom.json"
test -s "$trial/results/secondary.json"
test -s "$trial/results/joint-controls.json"
python="$stand/cache/jeplo-venv/bin/python"
render="$stand/runs/go2-mitsuba-transfer.Ms3wxS0A"
external="$stand/runs/go2-independent-stance-dev.WSG6rZT7"

PYTHONPATH="$trial/freeze/source" "$python" -B restoration/audit_causal_replay.py \
    --command-value --freeze "$trial/freeze" --dataset "$trial/results/dataset" --recordings "$stand/runs" \
    --output "$trial/results/causal-audit.json"
"$python" -B restoration/finalize_command_value.py --trial "$trial" --recordings "$stand/runs"
"$python" -B restoration/write_command_value_report.py --results "$trial/results" --transfer "$render" \
    --grandtour "$external/grandtour-motion-replay.json" --output "$trial/documents"
cp restoration/command_value_release_readme.txt "$trial/documents/README.txt"
if ! "$python" -c 'import json,sys; sys.exit("status" in json.load(open(sys.argv[1])))' "$trial/results/frontier-corrected.json"; then
    printf 'Primary tracking coverage is incomplete. Apply the frozen coverage rule when reporting the evidence.\n' >&2
    exit 3
fi
MPLCONFIGDIR="$stand/cache/matplotlib" "$python" -B restoration/plot_command_value.py \
    --frontier "$trial/results/frontier-corrected.json" --output "$trial/results/figures"
"$python" -B restoration/package_command_value.py --trial "$trial" --source "$stand/restoration" \
    --recordings "$stand/runs" --documents "$trial/documents" \
    --calibration "$stand/runs/go2-wait-calibration-dev.oFNistC8" \
    --training "$stand/runs/go2-restoration-highres-dev.cw6LpTto" \
    --motion-training "$stand/runs/go2-control-restoration-dev.gFXAIt2X" \
    --training-audit "$stand/runs/go2-fit-reproducibility.NWjmBVuu" \
    --headroom "$stand/runs/go2-command-value-headroom.JxScMTgl" --external "$external" \
    --command-clock "$stand/runs/go2-command-covered-dev.F1r3aAAe" --transfer "$render" \
    --output "$trial/release"
(cd "$trial/release" && sha256sum --quiet -c SHA256SUMS)
printf 'Release archives verified.\n'
