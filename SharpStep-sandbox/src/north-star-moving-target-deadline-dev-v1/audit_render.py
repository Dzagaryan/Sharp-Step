"""Независимый пересчёт интегрированной камеры по нативным журналам двух движущихся физических тел."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from world import ROOT,make_view,geometry,render
from measure import nps,digest,read,as_json
sys.path.insert(0,str(ROOT.parent/'north-star-wall-clock-v1'))
from tile_noise import TileNoise

def audit(d,r,arm,cohort):
    tag=r['clip_id']+'-'+arm;path=ROOT/cohort/tag
    ph=nps(path/'physics/trajectory.npz');obj=nps(path/'physical-target.npz')
    t=ph['time_s'];rot=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    points=ph['camera_position_m'][0];moving=obj['measured_xyz'];seed=r['scene_seed']
    view=make_view(d,seed);noise=TileNoise(seed,1000,'serial',pin=False)
    fr=read(path/'branch.json')['frames'];ids=sorted(set([0,r['probe'],71]))
    try:
        for i in ids:
            f=fr[i];c=(i+.5)/30;ms=f['exposure_ms']
            ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
            pos=np.stack([np.interp(ts,t,x) for x in points.T],axis=1)
            obj_i=np.stack([np.interp(ts,t,x) for x in moving.T],axis=1)
            total=np.zeros((216,384,3),dtype='f8')
            for a,q,b in zip(pos,rot(ts).as_matrix(),obj_i,strict=True):
                geometry(d,view,b);view.paint(a,q);total+=view.linear
            linear=total/24
            noise.prepare(i,ms);raw=noise.acquire(linear,i,ms)
            assert digest(render.to_uint8(linear))==f['linear_sha'] and digest(raw)==f['raw_sha'],(tag,i)
    finally:noise.close()
    return tag,ids
if __name__=='__main__':
    ans={}
    for cohort,file in (('calibration','calibration-design.json'),('cases','design.json')):
        d=read(ROOT/file);routes={r['clip_id']:r for r in d['clips']}
        for rt,arm in d['assignments']:
            name,ids=audit(d,routes[rt],arm,cohort)
            ans[name]=ids
    as_json(ROOT/'radiance-audit.json',dict(cases=len(ans),exposures=sum(map(len,ans.values())),verified=ans))
