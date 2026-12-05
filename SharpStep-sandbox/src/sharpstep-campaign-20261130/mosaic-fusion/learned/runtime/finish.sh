set -eu
py=/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python
while [ ! -f runtime/outcomes-4prep.json ]; do sleep 2; done
MPLCONFIGDIR=/tmp/sharp-cfa-mpl OPENBLAS_NUM_THREADS=1 taskset -c 30 "$py" -B runtime/figure.py
OPENBLAS_NUM_THREADS=1 taskset -c 30 "$py" -B runtime/report_results.py
python3 runtime/audit.py
OPENBLAS_NUM_THREADS=1 taskset -c 30 "$py" -B report.py
MPLCONFIGDIR=/tmp/sharp-cfa-mpl OPENBLAS_NUM_THREADS=1 taskset -c 30 "$py" -B final_report.py
(cd runtime && sha256sum PROTOCOL.md SCHEDULE.md E-THREADS.md REPEAT.md ADAPTIVE.md engine.py feature.cpp adaptive.py clock.py threads_clock.py adaptive_clock.py outcomes.py adaptive_outcomes.py selected-6e.json outcomes-3p.json outcomes-4p.json outcomes-6e.json outcomes-6emt.json outcomes-4prep.json adaptive-outcomes-3p.json adaptive-outcomes-4p.json adaptive-outcomes-6e.json bundle-check.json verification.json README.md deadline-and-track.png sharpstep-registered-rgb.tar.gz > results.sha256)
