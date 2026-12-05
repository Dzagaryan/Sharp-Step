"""Повтор экспозиции по фактическим положениям обоих тел и по K выбранной камеры."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
OLD=RUNS/'north-star-moving-target-deadline-dev-v1'
D=json.loads((ROOT/'design.json').read_text())
sys.path.insert(0,str(OLD))
from world import geometry,make_view,render
from visual_servo import ServoVision
from photon_restore import filter_rgb
sys.path.insert(0,str(RUNS/'north-star-wall-clock-v1'))
from tile_noise import TileNoise
cv2.setNumThreads(1)
CORNERS=np.array(list(product((-1,1),repeat=3)))
FAR=np.array([100.,100.,100.,101.,101.,101.])


def read(p):return json.loads(p.read_text())
def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}


def outside(xyz,pos,r,fx):
    x,y,z=((xyz+np.asarray(D['size'])*CORNERS/2-pos)@r).T
    sides=np.array([x,192*x-fx*y,192*x+fx*y,108*x-fx*z,108*x+fx*z])
    return bool(np.any(np.max(sides,axis=1)<-1e-8))


def collect_case(route,mode):
    native=mode=='wide_closed'
    rid=route['clip_id']
    path=(ROOT if native else OLD)/'cases'/(rid+'-base')
    src=read(path/'branch.json');fr=src['frames'];act=nps(path/'actors.npz')
    body=nps(path/'physics/trajectory.npz');obj=nps(path/'physical-target.npz')
    np.testing.assert_array_equal(body['time_s'],obj['time_s'])
    t=body['time_s'];cam=body['camera_position_m'][0];moving=obj['measured_xyz']
    slerp=Slerp(t,Rotation.from_quat(body['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    np.testing.assert_array_equal(act['joint_target'],body['joint_target_issued_rad'][0,1:])
    np.testing.assert_array_equal(act['body_request'],body['body_command_m_s_rad_s'][0,1:])
    np.testing.assert_allclose(act['time_s'],np.arange(120)/50,atol=1.e-9,rtol=0)
    actual={r['selected']:r for r in src['applied'] if r['selected'] is not None}
    for r in src['applied']:
        assert fp(act['raw_actor'][r['tick']])==r['actor_sha'] and abs(r['actual_sim_s']-r['tick']/50)<1e-7
    base_path=OLD/'cases'/(rid+'-base')
    w=read(path/'target-witness.json')
    assert w['usd']['collision'] and w['usd']['kinematic'] and w['usd']['shader_rgb']==D['target_rgb']
    assert all(h['hit'] and 'moving_target' in h['path'] and abs(h['distance']-h['expected_m'])<.002
               for v in w['rays'] for h in v['hits'])
    fx=D['original_fx_px'] if mode=='old' else D['wide_fx_px']
    if native:
        import stream_restore_gs
        from photon_servo import PhotonServo
        stream_restore_gs.FX=fx
        decoder=stream_restore_gs.FastGSDecoder()
        state=nps(path/'optical-state.npz')
        np.testing.assert_array_equal(state['lens'],[fx,fx,191.5,107.5]);np.testing.assert_array_equal(state['exposure_ms'],[v['exposure_ms'] for v in fr])
        other_body=nps(base_path/'physics/trajectory.npz')
        base_acts=nps(base_path/'actors.npz')
        a0=base_acts['raw_actor'];a1=act['raw_actor']
        fork=np.flatnonzero(np.any(a0!=a1,axis=1))
        tick=int(fork[0]) if len(fork) else len(a0)
        equal=t<=tick/50+1e-8
        for k in ('imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz'):
            np.testing.assert_array_equal(body[k][0,equal],other_body[k][0,equal])
        # Окружение воспроизводит тот же внешний путь независимо от выбранной камеры.
        base_obj=nps(base_path/'physical-target.npz')
        for k in ('time_s','measured_xyz','velocity_6d','q_xyzw','commanded_xyz'):
            np.testing.assert_array_equal(obj[k],base_obj[k])
    else:tick=None
    view=make_view(D,route['scene_seed']);view.lens[:2]=fx
    noise=TileNoise(route['scene_seed'],1000,'serial',pin=False)
    def interp(ts,array):return np.stack([np.interp(ts,t,col) for col in array.T],axis=1)
    images=nps(path/'images.npz');out=[]
    try:
        for i,srcfr in enumerate(fr):
            c=(i+.5)/30;ms=srcfr['exposure_ms'];ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
            ps=interp(ts,cam);rs=slerp(ts).as_matrix();xs=interp(ts,moving)
            assert fp(xs)==srcfr['target_samples_sha']
            lsum=np.zeros((216,384,3),'f8');areas=[];off=0
            for p,r,x in zip(ps,rs,xs,strict=True):
                geometry(D,view,x);view.paint(p,r)
                lsum+=view.linear
                num=int((view.ids==3).sum());areas.append(num)
                if not num:off+=int(outside(x,p,r,fx))
            lin=lsum/24;noise.prepare(i,ms);raw=noise.acquire(lin,i,ms)
            raw_sha=fp(raw)
            if mode!='wide_fixed':
                assert fp(render.to_uint8(lin))==srcfr['linear_sha'] and raw_sha==srcfr['raw_sha']
                np.testing.assert_array_equal(raw,images['raw'][i])
            # При нулевой видимости исключаем остальные тела только для установления причины.
            cause='visible'
            if not max(areas):
                if off==24:cause='outside'
                else:
                    original=view.boxes[1:].copy();view.boxes[1:]=FAR
                    alone=False
                    for p,r,x in zip(ps,rs,xs,strict=True):
                        geometry(D,view,x);view.paint(p,r);alone|=bool(np.any(view.ids==3))
                    view.boxes[1:]=original
                    cause='occluded' if alone else 'no_projected_ray'
            geometry(D,view,interp([c],moving)[0]);view.paint(interp([c],cam)[0],slerp([c]).as_matrix()[0])
            pix=np.where(view.ids==3)[1];area=len(pix);center=float(pix.mean()) if area else None
            raw_u=ServoVision.find_box(raw)
            output=images['enhanced'][i] if mode!='wide_fixed' else None
            if native:
                reproduced=filter_rgb(raw,1000,ms)
                pred=state['pose'][i]
                if np.any(pred):
                    samples=[]
                    for offset in PhotonServo.endpoints(pred,ms):
                        rotate=Rotation.from_rotvec(offset[3:]).as_matrix().astype('f4')
                        xyz=cv2.transform(decoder.points-offset[:3].astype('f4'),rotate.T)
                        k=-fx/np.maximum(xyz[:,:,0],.1)
                        u=(191.5+xyz[:,:,1]*k).astype('f4');v=(107.5+xyz[:,:,2]*k).astype('f4')
                        maps=cv2.convertMaps(u,v,cv2.CV_16SC2)
                        samples.append(cv2.remap(reproduced,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
                    mean=cv2.addWeighted(samples[0],.5,samples[1],.5,0)
                    gain=float(decoder.weights[-1]);reproduced=cv2.addWeighted(reproduced,1.+gain,mean,-gain,0)
                np.testing.assert_array_equal(reproduced,output)
            entry=actual.get(i)
            if output is None:post_u=used=used_sha=None
            else:
                assert fp(output)==srcfr['enh_sha'];post_u=ServoVision.find_box(output)
                if entry is None:used=used_sha=None
                else:
                    used,used_sha=entry['tick'],entry['actor_sha']
                    assert post_u==entry['u']
                    if post_u is not None:
                        expected=np.clip(-2.4*((post_u-191.5)/fx-D['angular_reference_tangent']),-.7,.7)
                        assert abs(act['body_request'][used,2]-expected)<2.e-7
                    elif used>0:assert act['body_request'][used,2]==act['body_request'][used-1,2]
            def correct(u,eps):return u is not None and area>=25 and abs(center-u)<=eps
            out.append(dict(route=rid,mode=mode,frame=i,primary=i<60,fx=fx,exposure_ms=ms,raw_sha=raw_sha,
                 actor_tick=used,actor_sha=used_sha,raw_u=raw_u,post_u=post_u,area=area,center=center,pose_min_area=min(areas),
                 pose_max_area=max(areas),subposes_zero=sum(a==0 for a in areas),subposes_outside=off,cause=cause,
                 raw_correct=correct(raw_u,20.),post_correct=None if output is None else correct(post_u,20.),
                 used_correct=None if output is None else used is not None and correct(post_u,20.),
                 used_angular_correct=None if output is None else used is not None and correct(post_u,20.*fx/276.),
                 aim_error_deg=None if not area else abs(np.degrees(np.arctan((center-191.5)/fx)-np.arctan(D['angular_reference_tangent'])))))
    finally:noise.close()
    root=cam-slerp(t).apply(D['camera_offset_m'])
    tilt=np.rad2deg(np.arccos(np.clip(slerp(t).as_matrix()[:,2,2],-1,1)))
    return dict(route=rid,mode=mode,path=str(path.relative_to(RUNS)),first_different_actor_tick=tick,
                min_body_height_m=float(root[:,2].min()),max_tilt_deg=float(tilt.max()),
                raw_actor_sha=fp(act['raw_actor']),rows=out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('route');ap.add_argument('mode',choices=['old','wide_fixed','wide_closed']);args=ap.parse_args()
    route=next(r for r in D['clips'] if r['clip_id']==args.route)
    p=ROOT/'scores';p.mkdir(exist_ok=True)
    output=collect_case(route,args.mode)
    (p/(args.route+'-'+args.mode+'.json')).write_text(json.dumps(output,separators=(',',':'),default=np.generic.item,allow_nan=False)+'\n')
