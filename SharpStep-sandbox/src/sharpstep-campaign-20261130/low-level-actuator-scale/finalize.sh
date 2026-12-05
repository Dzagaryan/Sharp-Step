set -eu
py=../../../cache/jeplo-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
until [ -f test/cached-timing.json ] && [ -f learning-curve.png ] && [ -f test/midpoint-check.json ];do sleep 2;done
taskset -c 18 "$py" -Bu report.py
sha256sum --quiet -c registration.sha256
sha256sum --quiet -c before-validation.sha256
python3 - <<'PY'
from pathlib import Path
import re,json,hashlib
d=json.load(open('frozen.json'))
for p,h in d['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
p=Path('README.md')
missing=[t for t in re.findall(r'\]\(([^)]+)\)',p.read_text()) if not Path(t).exists()]
assert not missing,missing
print('All report links and frozen checks verified')
PY
date -u +%FT%TZ > completed-utc.txt
