#!/usr/bin/env bash
set -euo pipefail

optical=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
stand=$(cd -- "$optical/../.." && pwd -P)
trial="$stand/runs/go2-command-value-trial.52Nva0ZI"
stage="$optical/parallel-render"
exec > "$stage/activation.log" 2>&1
printf '%s\n' "$BASHPID" > "$stage/activation.pid"

renderer=${1:?Expected renderer launcher PID}
test -r "/proc/$renderer/stat"
token=$(awk '{print $22}' "/proc/$renderer/stat")
while [[ ! -s "$stage/verified-render.json" ]]; do
    if [[ ! -r "/proc/$renderer/stat" ]] || [[ "$(awk '{print $22}' "/proc/$renderer/stat" 2>/dev/null)" != "$token" ]]; then
        printf 'Prepared render ended without a verified receipt. The original optical queue is available.\n' >&2
        exit 3
    fi
    sleep 15
done

check_process() {
    local process=$1 description=$2
    [[ -r "/proc/$process/stat" ]] && tr '\0' ' ' < "/proc/$process/cmdline" | rg -qF -- "$description"
}

# Replace only the five downstream waiters while the nominal six-case scorer is active.
check_process 1940777 '--endpoints-only'
check_process 1756878 'go2-command-value-trial.52Nva0ZI'
check_process 1757944 'postprocess.sh'
test ! -e "$optical/dataset"
test ! -e "$optical/result.json"
test ! -e "$optical/release/archives.json"
test ! -e "$trial/combined-release-audit.json"
test -z "$(docker ps --quiet --filter name=sharpstep-optical-confirm)"

ids=(1873948 1846125 1811287 1775486 1758193)
descriptions=('Waiting for release or timing verification process' 'timing-sensitivity/execute.sh' 'Waiting for release build process' \
              'Companion release is waiting for optical scoring' 'run-locked-optical-test.sh')
logs=("$trial/paper-build.log" "$trial/timing-sensitivity/run.log" "$trial/combined-release-audit.log" "$optical/package.log" "$optical/run.log")
waiters=()
for offset in "${!ids[@]}"; do
    process=${ids[$offset]}
    if [[ -r "/proc/$process/stat" ]]; then
        check_process "$process" "${descriptions[$offset]}"
        [[ "$(ps -o stat= -p "$process")" == S* ]]
        waiters+=("$process")
    fi
    cp "${logs[$offset]}" "$stage/waiter-$process.log"
done
test "${#waiters[@]}" -gt 0
printf 'Prepared optical render verified. Replacing waiting launchers %s. Nominal scorer PID 1940777 still active.\n' "${waiters[*]}"
kill -TERM "${waiters[@]}"
exec bash "$optical/finish-ready-optical-study.sh" 1756878 1757944
