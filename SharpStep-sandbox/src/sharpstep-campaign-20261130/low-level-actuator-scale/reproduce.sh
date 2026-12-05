#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/sharp-actuator-scale-mpl
sha256sum --quiet -c registration.sha256
# Existing complete captures are reused; the six recorded CPU lanes only run when captures are missing.
python3 -Bu launch.py
for part in old18 old36 train validation; do "$py" -Bu bank.py "$part"; done
for size in 18 54 100 174; do "$py" -Bu fit.py "$size"; done
"$py" -Bu study.py validation
"$py" -Bu mid_audit.py validation
"$py" -Bu bank.py test
"$py" -Bu study.py test
"$py" -Bu mid_audit.py test
"$py" -Bu verify.py
"$py" -Bu imaging.py
"$py" -Bu prefix_observer.py
"$py" -Bu cached_prefix.py
"$py" -Bu conditioning.py
"$py" -Bu figures.py
"$py" -Bu report.py
