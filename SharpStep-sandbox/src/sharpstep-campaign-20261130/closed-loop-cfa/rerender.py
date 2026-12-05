"""Recreate packed photons from stored physics poses and a moving world, with no use of logged images."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import hashlib,json,sys
from check_camera import D,base,cam
from design import dump

def run(live=False):
    cfg=json.loads((D/'dev/design.json').read_text())
    rows=[]
    for c in cfg['clips']:
        arms=['mhc-live','wiener-live','tiny-live'] if live else cfg['arms']+['tiny-matched']
        for m in arms:
            path=D/'dev/runs'/c['clip_id']/m
            with np.load(path/'physics/trajectory.npz') as ar:
                t=ar['time_s'];p=ar['camera_position_m'][0];q=ar['camera_orientation_wxyz'][0]
            rr=Rotation.from_quat(q[:,[1,2,3,0]])
            c0=cam.Stage(base.scene,p[0].copy(),rr[0].as_matrix(),c)
            recorded=json.loads((path/'vision/input-hashes.json').read_text())
            op=cam.Tiny({'tiny':'reg5edge','wiener':'wiener'}.get(m.split('-')[0],'mhc'),50,20)
            with np.load(path/'vision/targets.npz') as raw:
                for fid in [0,25]:
                    ctr=(fid+.5)/30
                    at=ctr+(np.arange(48)+.5-24)*.020/48
                    pos=np.column_stack([np.interp(at,t,v) for v in p.T])
                    nxt=np.searchsorted(t,at[-1]-1e-10)
                    s=Slerp(t[max(0,nxt-11):nxt+1],rr[max(0,nxt-11):nxt+1])
                    buf=np.zeros((216,384,3),'f4')
                    for stamp,pt,rot in zip(at,pos,s(at).as_matrix()):buf+=c0.draw(stamp,pt,rot)
                    packed=cam.sensor(buf/48,c['seed'],fid)
                    hh=hashlib.sha256(packed).hexdigest()
                    assert hh==recorded[fid]
                    assert raw[str(fid)+'raw'].tobytes()==packed
                    rgb=op.process(packed);assert np.array_equal(rgb,raw[str(fid)+'rgb'])
                    rows.append(dict(case=c['clip_id'],arm=m,frame=fid,raw_sha256=hh,rgb_sha256=hashlib.sha256(rgb).hexdigest()))
            op.close()
    dump(D/'dev'/('rerender-live.json' if live else 'rerender.json'),{'frames':len(rows),'raw_bytes':len(rows)*124416,'rgb_channel_values':len(rows)*248832,'reconstructions':rows})
if __name__=='__main__':run(len(sys.argv)>1)
