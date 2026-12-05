"""Проверка наличия настоящих ранее собранных измерений с интервалом 1 мс."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
series=ROOT.parent/'north-star-native-clock-v1'
paths=sorted(list((series/'rate-1000').glob('*/*/physics/trajectory.npz'))+list((series/'short-exposure/rate-1000').glob('*/*/physics/trajectory.npz')))
audit=[]
for f in paths:
    meta=read(f.with_name('metadata.json'))
    with np.load(f) as z:
        t=z['time_s'];imu=z['imu'][0];act=z['joint_target_applied_s'];joint=z['joint_target_issued_rad']
        np.testing.assert_allclose(np.diff(t),.001,rtol=0,atol=1e-9)
        np.testing.assert_allclose(np.diff(act),.020,rtol=0,atol=1e-9)
        assert abs(meta['sample_dt_s']-.001)<1e-9 and abs(meta['controller_dt_s']-.020)<1e-9
        assert joint.shape[-1]==12 and np.any(np.diff(joint[0],axis=0)!=0)
        audit.append(dict(source=str(f.relative_to(ROOT.parent)),observations=len(t),seed=meta['seed'],unique_imu=len(np.unique(imu,axis=0)),joints=len(act)))
f=ROOT.parent/'research-isaac5-1khz-dev-v1/recordings/exposure-restoration-state-flat-218301/data/trajectories.npz'
with np.load(f) as z:
    t=z['time_s'];np.testing.assert_allclose(np.diff(t),.001,rtol=0,atol=1e-9)
    pair=dict(path=str(f.relative_to(ROOT.parent)),samples=len(t),imu_shape=list(z['imu'].shape))
out=dict(clock_cases=audit,matched_pair=pair,baseline_published_metrics='../north-star-native-clock-v1/results.json')
(ROOT/'archive.json').write_text(json.dumps(out,indent=2)+'\n')
