import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
source=HERE.parent/'four-stage-rates-live-v1'
d=json.loads((source/'design.json').read_text())
rng=np.random.default_rng(2404761)
jobs=[]
for r in d['clips']:
    r['probe']=int(rng.integers(6,66))
    for dose in ('clone','lag1','lag2','omit'):
        jobs.append([r['clip_id'],dose])
d['assignments']=jobs
(HERE/'design.json').write_text(json.dumps(d,indent=2)+'\n')
