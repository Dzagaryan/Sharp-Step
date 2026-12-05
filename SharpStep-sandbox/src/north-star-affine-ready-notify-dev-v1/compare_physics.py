"""Сверяет причинный префикс и физическую идентичность/расхождение во всех парах."""
import json
from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def check():
    d=load(H/'design.json');summary=load(H/'results.json')
    results={}
    for c in d['clips']:
        rid=c['clip_id'];pairs={}
        for pair,v in summary['pairs'][rid].items():
            a,b=pair.split('_vs_');p,q=[H/'cases'/(rid+'-'+z) for z in (a,b)];k=v['motors']['raw_actor']['first']
            with np.load(p/'physics/trajectory.npz') as x,np.load(q/'physics/trajectory.npz') as y:
                t=x['time_s'];assert np.array_equal(t,y['time_s'])
                diffs={}
                for key in ('camera_position_m','camera_orientation_wxyz','joints','imu','contacts_n','foot_position_b_m'):
                    if key not in x:continue
                    aa=x[key][0];bb=y[key][0]; changed=np.flatnonzero(np.any((aa!=bb).reshape(len(t),-1),axis=1));first=int(changed[0]) if changed.size else None
                    if k is None:assert first is None
                    elif first is not None:assert t[first]>=k/50-1e-10,(rid,a,b,k,first)
                    diffs[key]=dict(first_sample=first,first_time_s=None if first is None else float(t[first]))
            with np.load(p/'vision/frames.npz') as x,np.load(q/'vision/frames.npz') as y:
                ends=x['subframe_s'][:,-1]
                n=len(ends) if k is None else int(np.searchsorted(ends,k/50+1e-10,side='right'))
                for key in ('raw','enhanced'):
                    np.testing.assert_array_equal(x[key][:n],y[key][:n])
                if k is None:
                    for key in ('ms','centers_s','subframe_s'):np.testing.assert_array_equal(x[key],y[key])
            pairs[pair]=dict(identical_entire_actor=k is None,rgb_prefix_frames=n,first_different_observed_rgb=v['first_different_rgb'],geometry=diffs)
        results[rid]=pairs
    return results
if __name__=='__main__':
    out=check();p=H/'prefix.json'
    if '--check' in sys.argv:assert out==load(p)
    else:p.write_text(json.dumps(out,indent=2)+'\n')
