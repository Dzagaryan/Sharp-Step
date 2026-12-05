"""Check GS2/GS8 native integration on integrated routes, per physically applied exposure."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;STAND=HERE.parents[1];sys.path.insert(0,str(STAND/'control_gs'))
from render import Renderer,to_uint8,write_json
from concurrent_camera import ConcurrentIntegrator
from gather_launcher import load


def check(case,out,fast=False):
    if out.is_file():return json.loads(out.read_text())
    ctl=json.loads((case/'vision/controller.json').read_text());rows=ctl['rows'];centers=np.array([r['center_s'] for r in rows]);ms=[r['exposure_ms'] for r in rows]
    with np.load(case/'physics/trajectory.npz') as z:t=z['time_s'];p=z['camera_position_m'][0];r=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    def pos(time):return np.stack([np.interp(time,t,x) for x in p.T],axis=-1)
    cam=Renderer.from_pose(pos(centers[0]),r(centers[0]).as_matrix(),ctl['seed'],True);parallel=ConcurrentIntegrator(cam,6)
    if fast:
        vector=load()
        for v in parallel.views:v.call=vector
    recorded=case/'vision/photon-stages.json';actual=json.loads(recorded.read_text())['frames'] if recorded.exists() else None
    errs=[];match=[]
    for index,(center,exposure) in enumerate(zip(centers,ms)):
        def image(n):
            tmp=center+((np.arange(n)+.5)/n-.5)*.001*exposure
            return to_uint8(parallel.radiance(pos(tmp),r(tmp).as_matrix()))
        ref=image(96);normal=image(24);d=np.abs(ref.astype(np.int16)-normal.astype(np.int16));errs.append([float(d.mean()),float(np.quantile(d,.99))]);
        if actual is not None:match.append(hashlib.sha256(normal).hexdigest()==actual[index]['integrated_rgb_sha256'])
    parallel.pool.shutdown()
    report=dict(frames=len(rows),passed=all(a<=.25 and b<=2 for a,b in errs) and all(match),intended_samples=24,reference_samples=96,
                independent_source='vector gather match audited against scalar pinhole' if fast else 'original scalar native pinhole',
                exposure_ms=ms,max_mae=float(np.max(errs,axis=0)[0]),max_p99=float(np.max(errs,axis=0)[1]),actual_rgb_matched=sum(match),per_frame=errs)
    write_json(out,report);print(case.name,case.parent.parent.name,report['passed'],report['max_mae'],report['max_p99'],flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--clips',default=','.join(f'{i:02d}' for i in range(1,13)));p.add_argument('--fast',action='store_true');p.add_argument('--arms',default='motion_c-photon_c,motion_s-photon_s,fixed8-photon');p.add_argument('--direct',action='store_true');a=p.parse_args()
    for clip in a.clips.split(','):
        for arm in a.arms.split(','):
            fold=a.root/(f'{clip}-{arm}' if a.direct else f'{clip}/1000/{arm}')
            check(fold,a.out/f'{clip}-{arm}.json',a.fast)
