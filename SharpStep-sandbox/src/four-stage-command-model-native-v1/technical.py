"""One complete repeat of each failed cadence family; freeze and retain original observations."""
import json
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
from repeat import invalid
d=json.loads((H/'design.json').read_text())
scores=json.loads((H/'results.json').read_text())['routes'];failed=[(r,a) for r,a in d['assignments'] if not scores[r]['arms'][a]['receipt']['engineering_ok']]
routes=sorted(set(r for r,a in failed))
order=[(r,a) for r,a in d['assignments'] if r in routes]
(H/'technical.json').write_text(json.dumps(dict(failed=failed,assignments=order,reason='One whole block per family with a pre-existing station-gate failure.'),indent=2)+'\n')
for r,a in order:
    subprocess.run([sys.executable,str(H/'launch.py'),r,a],env=dict(os.environ,SHARPSTEP_LIVE_COHORT='technical-repeat'),check=True)
