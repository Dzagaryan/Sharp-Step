#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
trial="$stand/runs/go2-command-value-trial.52Nva0ZI"
py="$stand/cache/jeplo-venv/bin/python"
cd -- "$stand"
exec > "$optical/suite.log" 2>&1
printf '%s\n' "$BASHPID" > "$optical/parallel-render/suite.pid"

test -s "$optical/parallel-render/verified-render.json"
if [[ ! -s "$optical/result.json" ]]; then
    bash "$optical/run-locked-optical-from-render.sh" "$@"
fi
test -s "$optical/result.json"

(
    PYTHONPATH="$trial/freeze/source" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        "$py" -B restoration/audit_causal_replay.py --dataset "$optical/dataset" --recordings "$stand/runs" \
        --freeze "$trial/freeze" --optical-study "$optical" --output "$optical/causal-audit.json"
    "$py" -B restoration/package_optical_headroom.py --experiment "$optical" --nominal "$trial" \
        --pilot "$stand/runs/go2-shutter-headroom-dev.YwwuPLz9" --output "$optical/release" --resume
    (cd "$optical/release" && sha256sum --quiet -c SHA256SUMS)
    printf 'Longer-shutter release verified.\n'
) > "$optical/package.log" 2>&1
(
    "$py" -B restoration/audit_command_value_release.py --nominal "$trial/release" --optical "$optical/release" \
        --check-volume-hashes --output "$trial/combined-release-audit.json"
    printf 'Both published volume sets and both extracted statistical decisions verified.\n'
) > "$trial/combined-release-audit.log" 2>&1
bash "$trial/timing-sensitivity/execute.sh"
bash "$trial/verify-assembled-manuscript.sh"
printf 'Optical scoring, both releases, timing sensitivity and manuscript verified.\n'
