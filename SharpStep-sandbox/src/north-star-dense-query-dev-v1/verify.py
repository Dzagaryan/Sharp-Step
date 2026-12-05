"""Independently project all 120 initial integer rays and all 60 physics times on route 03."""
import argparse,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
from analyze import H,R,rd,wr,sel,rayx
def main(out):
    cv2.setNumThreads(1)
    pack=R/'north-star-ready-point-prospective-v1';case=pack/'cases/prospective-03-ready-affine';d=rd(pack/'design.json')
    scene=rd(R/'north-star-collider-scene-dev-v1/design.json')['scene']
    with np.load(case/'vision/frames.npz') as z:im=z['enhanced'][0];centers=z['centers_s'][:60]
    with np.load(case/'physics/trajectory.npz') as z:times=z['time_s'];pc=z['camera_position_m'][0];q=Slerp(times,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    with np.load(case/'physical-target.npz') as z:tm=z['time_s'];target=z['measured_xyz']
    def poses(t):
        p=np.array([np.interp(t,times,row) for row in pc.T]);r=q(t)
        mov=np.array([np.interp(t,tm,row) for row in target.T]);return p,r,rayx.planes(scene,d,mov)
    fx,cx,cy=d['wide_fx_px'],d['cx_px'],d['cy_px'];beg=float(centers[0]);start,r,faces=poses(beg)
    real=np.asarray(rd(case/'events.json')['frames'][0]['worker']['point']['xy'])
    def bearing(uv):
        x,y=(uv-np.array([cx,cy]))/fx
        return np.degrees([np.arctan(x),np.arctan(y/np.hypot(1,x))])
    prior=bearing(real);nom=bearing(np.array([238.3,107.5]))
    pixels=[]
    for y,x in itertools.product(range(55,160),range(142,326)):
        u=np.array([x,y]);a=bearing(u);delta=abs(a-prior)
        if delta[0]>1 or delta[1]>4 or abs(a[0]-nom[0])>abs(prior[0]-nom[0])+1 or abs(a[1]-nom[1])>max(4.5,abs(prior[1]-nom[1])):continue
        if (np.ptp(im[y-4:y+5,x-4:x+5],axis=-1)>28).any():continue
        pixels.append(u)
    def query(u):
        ray=r.apply([1.,(cx-u[0])/fx,(cy-u[1])/fx]);return rayx.first_hit(start,ray,faces)
    world=[];ids=[]
    for uv in pixels:
        center=query(uv)
        if all(query(uv+np.array([dx,dy]))[1:5]==center[1:5] for dx,dy in itertools.product(range(-2,3),repeat=2)):
            world.append(center[-1]);ids.append(center[1])
    acts={a['selected']:a['sim'] for a in rd(case/'events.json')['acts'] if a['selected'] is not None}
    evaluated={}
    for label,ts in [('center',list(centers)),('act',[acts[i] for i in range(60)])]:
        simultaneous=np.ones(len(world),bool)
        for t in ts:
            p,o,fs=poses(t)
            for i,(xyz,kind) in enumerate(zip(world,ids)):
                v=xyz-p;local=o.inv().apply(v);u=cx-fx*local[1]/local[0];j=cy-fx*local[2]/local[0]
                hit=rayx.first_hit(p,v,fs)
                simultaneous[i]&=bool(0<=u<=383 and 0<=j<=215 and local[0]>0 and hit is not None and
                    hit[1]==kind and np.linalg.norm(hit[-1]-xyz)<.0001)
        evaluated[label]=int(simultaneous.sum())
    original=rd(H/'geometry-03.json')
    assert (len(pixels),len(world),evaluated['act'],evaluated['center'])==(original['total_pixels'],original['qualified'],original['fully_visible_act'],original['fully_visible_centers'])
    wr(out,dict(independently_enumerated=len(pixels),initial_common_face_25=len(world),visible_entire_route=evaluated))
if __name__=='__main__':
    main(Path(sys.argv[1]))
