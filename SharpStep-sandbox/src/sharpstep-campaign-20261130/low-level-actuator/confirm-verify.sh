set -eu
while [ ! -f confirm/repeat/confirm-001-policy/done ] || [ "$(find confirm/captures -name done | wc -l)" -ne 72 ] || [ ! -f packet-frozen.json ]; do sleep 3; done
sha256sum --quiet -c confirm-registration.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/sharp-actuator-mpl
py=../../../cache/jeplo-venv/bin/python
taskset -c 18 "$py" -Bu evaluate.py confirm > confirm-score.log &
evaluate_pid=$!
taskset -c 19 "$py" -Bu replay.py confirm > confirm-replay.log &
replay_pid=$!
taskset -c 21 "$py" -Bu receipt_check.py confirm > confirm-receipt.log
taskset -c 20 "$py" -Bu packet_control.py test > confirm-packet.log
wait "$evaluate_pid"
wait "$replay_pid"
taskset -c 20 "$py" -Bu points_check.py confirm > confirm-points.log
taskset -c 20 "$py" -Bu figure.py confirm
taskset -c 20 "$py" -Bu validate_observer.py confirm > confirm-observer.log
