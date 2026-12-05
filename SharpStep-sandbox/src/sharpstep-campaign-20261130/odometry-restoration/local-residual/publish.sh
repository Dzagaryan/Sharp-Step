set -eu
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
while [ "$(find independent/scores -name complete.json 2>/dev/null | wc -l)" -lt 30 ]; do
  if test -f independent/scoring.log && rg -q 'Traceback|RuntimeError:' independent/scoring.log; then exit 2; fi
  sleep 2
done
"$py" -B independent/report.py > independent/summary.log
MPLCONFIGDIR=/tmp/sharpstep-preview-mpl "$py" -B result_figure.py
"$py" -B host_online.py > host.log 2>&1
