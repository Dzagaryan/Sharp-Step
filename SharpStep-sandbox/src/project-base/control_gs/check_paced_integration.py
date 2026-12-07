"""Check all emitted exposures of a paced route against its own independent GS96 oracle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from concurrent_camera import ConcurrentIntegrator
from render import Renderer,to_uint8,write_json

STAND=Path(__file__).resolve().parents[1]
ROOT=STAND/'runs/north-star-wall-clock-v1'


def check(run=None,workers=8):
    if run is None:
        source=STAND/'runs/north-star-servo-dev-v1/raw-0/physics/trajectory.npz'
        centers=(np.arange(72)+.5)/30
        seed=1264201
        tested=(6,12,24,48)
        dest=ROOT/'online-camera-quadrature.json'
        delivered=None
    else:
        source=run/'physics/trajectory.npz'
        controller=json.loads((run/'vision/controller.json').read_text())
        centers=np.array([row['center_s'] for row in controller['rows']]);seed=controller['seed']
        tested=(controller['subframes'],)
        dest=run/'vision/quadrature-audit.json'
        delivery=json.loads((run/'vision/async-delivery.json').read_text())
        delivered=[d['rgb_sha256'] for d in delivery]
        assert len(delivered)==len(centers)==controller['frame_count'] and np.allclose(np.diff(centers),1/30)
    with np.load(source) as z:
        t=z['time_s'];xyz=z['camera_position_m'][0]
        rot=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    p0=np.array([np.interp(centers[0],t,col) for col in xyz.T])
    view=Renderer.from_pose(p0,rot(centers[0]).as_matrix(),seed,True)
    parallel=ConcurrentIntegrator(view,workers);errors={n:[] for n in tested};exact=0
    for index,center in enumerate(centers):
        def render(count):
            moments=center+((np.arange(count)+.5)/count-.5)*.020
            p=np.column_stack([np.interp(moments,t,col) for col in xyz.T])
            return to_uint8(parallel.radiance(p,rot(moments).as_matrix()))
        reference=render(96).astype(np.int16)
        for n in tested:
            img=render(n)
            if delivered is not None and hashlib.sha256(img).hexdigest()==delivered[index]:exact+=1
            diff=np.abs(img.astype(np.int16)-reference)
            errors[n].append([float(diff.mean()),float(np.quantile(diff,.99))])
    parallel.pool.shutdown()
    allowed=[n for n,v in errors.items() if all(a<=.25 and p99<=2 for a,p99 in v)]
    result={'source':str(source.relative_to(STAND)),'frames':len(centers),'rule':'Each frame MAE<=0.25 and pixel p99<=2 RGB8 versus native N96 on the recorded trajectory',
            'jointly_passing_N':allowed,'per_frame_MAE_and_p99':errors}
    if delivered is not None:
        result['delivered_rgb_checksum_reproduced']=exact
        result['passed']=allowed==list(tested) and exact==len(delivered)
    write_json(dest,result)
    print(dest,allowed,exact,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();check(args.run.resolve() if args.run else None,args.workers)
