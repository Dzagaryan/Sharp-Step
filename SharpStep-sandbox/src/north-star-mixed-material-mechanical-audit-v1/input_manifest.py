"""Hash exactly the mechanical inputs, including the sampled clock array inside each RGB archive."""
import hashlib,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
roots=[H.parent/'north-star-mixed-material-native-dev-v1',H.parent/'north-star-mixed-material-phase-confirm-v1']
assert (H/'confirm-unblinded-utc.txt').exists()
result={}
for root in roots:
    d=json.loads((root/'design.json').read_text())
    for row in d['main_order']:
        case=root/'cases'/'-'.join(row)
        for name in ['events.json','material-witness.json','actors.npz','physics/trajectory.npz','finished.txt']:
            p=case/name;result[str(p.relative_to(H.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(case/'vision/frames.npz') as z:
            t=z['subframe_s'];assert t.shape==(72,24)
            result[str(case.relative_to(H.parent))+'/vision/frames.npz::subframe_s-f64']=hashlib.sha256(np.ascontiguousarray(t,dtype='<f8')).hexdigest()
print(json.dumps(result,indent=2,sort_keys=True))
