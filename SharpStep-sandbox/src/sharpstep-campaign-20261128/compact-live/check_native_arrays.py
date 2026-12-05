"""Recompute every optional buffer that actually reached native 12D control."""
from pathlib import Path
import json
import sys
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'student-restoration/portable'))
from scorer import Scorer,causal_fields,namesha
net=Scorer(threads=2);tr=[]
for path in sorted((H/'runs').glob('*/*/vision/arbitration.json')):
    report=json.loads(path.read_text())
    if report['mode']=='Photon':continue
    chosen=[x for x in report['frames'] if x['selected']=='Accelerated']
    if not chosen:continue
    with np.load(path.parent/'frames.npz') as z:
        raws,selected=z['raw'],z['output']
    with np.load(path.parent/'camera-imu.npz') as z:clock,imu=z['measured_s'],z['imu_flu']
    for x in chosen:
        i=x['i'];c=(i+.5)/30
        g,n=causal_fields(clock,imu,[c])
        assert n[0]==x['packets_at_prepare']
        k='rgb' if report['mode']=='RGB' else 'candidate'
        actual=net.predict(raws[i],g[0],(k,))[k]
        np.testing.assert_array_equal(actual,selected[i])
        tr.append(dict(route=path.parents[2].name,mode=report['mode'],frame=i,sha256=namesha(actual)))
assert len(tr)==2
(H/'production-equivalence.json').write_text(json.dumps(tr,indent=2)+'\n')
