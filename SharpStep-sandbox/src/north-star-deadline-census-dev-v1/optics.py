"""Проверка видимости, материала и фиксированного RAW-базиса на том же шумовом кадре."""
from collections import Counter
import csv
from itertools import product
import sys

from scipy.spatial.transform import Rotation,Slerp
import numpy as np

from audit import ROOT,RUNS,fp,read,write_csv,folder
sys.path.insert(0,str(folder('moving')))
from world import make_view,geometry,render
from measure import ServoVision
sys.path.insert(0,str(folder('wall-clock')))
from tile_noise import TileNoise

CORNERS=np.array(list(product((-1,1),repeat=3)))
FAR=np.array([100.,100.,100.,101.,101.,101.])


def outside(d,obj,p,q):
    corners=(obj+np.array(d['size'])/2*CORNERS-p)@q
    x,y,z=corners.T
    sides=np.array([x,(render.CX+.5)*x-render.FX*y,(render.W-.5-render.CX)*x+render.FX*y,
                      (render.CY+.5)*x-render.FX*z,(render.H-.5-render.CY)*x+render.FX*z])
    return bool(np.any(np.max(sides,axis=1)<-1e-8))


def evaluate(d,s):
    path=folder('moving')/'cases'/(s['clip_id']+'-base')
    rawrows=read(path/'branch.json')
    acts={r['selected']:r for r in rawrows['applied'] if r['selected'] is not None}
    with np.load(path/'physics/trajectory.npz') as ph,np.load(path/'physical-target.npz') as box:
        t=ph['time_s']
        cam=ph['camera_position_m'][0]
        rot=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
        moving=box['measured_xyz']
    view=make_view(d,s['scene_seed'])
    noise=TileNoise(s['scene_seed'],1000,'serial',pin=False)
    interp=lambda times,pos:np.stack([np.interp(times,t,x) for x in pos.T],axis=1)
    rows=[]
    try:
        with np.load(path/'images.npz') as im:
            raw=im['raw'];enh=im['enhanced']
            for i,fr in enumerate(rawrows['frames']):
                c=(i+.5)/30
                ms=fr['exposure_ms'];tt=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
                xyz=interp(tt,moving);poses=interp(tt,cam);qs=rot(tt).as_matrix()
                assert fp(xyz)==fr['target_samples_sha'] and fp(raw[i])==fr['raw_sha'] and fp(enh[i])==fr['enh_sha']
                u=ServoVision.find_box(enh[i]);other=ServoVision.find_box(raw[i])
                if i in acts:assert u==acts[i]['u']
                geometry(d,view,interp([c],moving)[0]);view.paint(interp([c],cam)[0],rot([c]).as_matrix()[0])
                xx=np.where(view.ids==3)[1];ar=len(xx);tx=None if not ar else float(xx.mean())
                deep=u is None or i not in acts
                # Ближайшая реально интегрированная поза даёт конструктивного свидетеля.
                # Отсутствие требует просмотра всех 24, в том числе краёв экспозиции.
                both=[np.zeros((216,384,3),'f8') for _ in range(2)] if deep else []
                any_hit=False;detalone=False;out=[];areas=[];check=None;raw_match=None
                order=range(24) if deep else [11]+[j for j in range(24) if j!=11]
                for j in order:
                    p,q,b=poses[j],qs[j],xyz[j];geometry(d,view,b);view.paint(p,q)
                    num=int(np.count_nonzero(view.ids==3));areas.append(num);any_hit|=num>0
                    if deep:
                        both[0]+=view.linear
                        if not num:
                            out.append(outside(d,b,p,q))
                            if not out[-1]:
                                save=view.boxes[1:].copy();view.boxes[1:]=FAR
                                view.paint(p,q);detalone|=bool(np.any(view.ids==3));view.boxes[1:]=save
                        view.boxes[0]=FAR;view.paint(p,q);both[1]+=view.linear
                    elif any_hit:break
                    else:out.append(outside(d,b,p,q))
                if deep:
                    true,absent=[a/24 for a in both]
                    assert fp(render.to_uint8(true))==fr['linear_sha']
                    def readout(linear):
                        noise.prepare(i,ms)
                        return noise.acquire(linear,i,ms)
                    a=readout(true);b=readout(absent)
                    assert fp(a)==fr['raw_sha'] and np.array_equal(a,raw[i])
                    raw_match=np.array_equal(a,b);check=np.array_equal(true,absent)
                    if not any_hit:assert check and raw_match
                cause=('target_pixel' if any_hit else 'outside_frustum' if len(out)==24 and all(out)
                       else 'occluded' if detalone else 'no_projected_pixel')
                rows.append(dict(route=s['clip_id'],frame=i,primary=i<60,received=i in acts,photon_u=u,raw_u=other,
                    center_area=ar,center_x=tx,photon_center_ok=ar>=25 and u is not None and abs(u-tx)<=20,
                    raw_center_ok=ar>=25 and other is not None and abs(other-tx)<=20,subposes_checked=len(areas),
                    max_witness_area=max(areas),subposes_outside=sum(out),deep=deep,cause=cause,
                    same_linear_without_target=check,same_noisy_raw_without_target=raw_match))
    finally:noise.close()
    return rows


if __name__=='__main__':
    d=read(folder('moving')/'design.json')
    rows=[]
    for s in d['clips']:
        rows.extend(evaluate(d,s))
    write_csv('exposure-visibility.csv',rows)
    import json
    def summarize(v):
        return dict(n=len(v),received=sum(r['received'] for r in v),photons_present=sum(r['cause']=='target_pixel' for r in v),
            photon_detected=sum(r['photon_u'] is not None for r in v),raw_detected=sum(r['raw_u'] is not None for r in v),
            center_supported=sum(r['center_area']>=25 for r in v),center_nonempty=sum(r['center_area']>0 for r in v),
            photon_geocorrect=sum(r['photon_center_ok'] for r in v),raw_geocorrect=sum(r['raw_center_ok'] for r in v),
            raw_only=sum(r['raw_center_ok'] and not r['photon_center_ok'] for r in v),
            photon_only=sum(r['photon_center_ok'] and not r['raw_center_ok'] for r in v),
            cause=dict(Counter(r['cause'] for r in v)),same_without_target=sum(r['same_noisy_raw_without_target'] is True for r in v))
    out={str(n):{sel:summarize([r for r in rows if r['frame']<n and test(r)]) for sel,test in
                 [('all',lambda r:True),('held',lambda r:r['received'] and r['photon_u'] is None)]} for n in (60,72)}
    (ROOT/'exposure-visibility.json').write_text(json.dumps(out,indent=2)+'\n')
