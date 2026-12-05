"""Истинная оптическая геометрия движущегося тела и проверка связи RGB с актуатором."""
import hashlib,json,math
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

import sys
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'north-star-moving-target-deadline-dev-v1'
sys.path.insert(0,str(PARENT))
from world import desired,geometry,make_view
from visual_servo import ServoVision

cv2.setNumThreads(1)
read=lambda p:json.loads(p.read_text())
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def as_json(p,z):p.write_text(json.dumps(z,indent=2,allow_nan=False,default=np.generic.item)+'\n')
def target_curve(d,route,target,static):
    t=target['time_s'];xyz=target['measured_xyz'];cmd=target['commanded_xyz']
    expected=np.array([desired(d,route,s,static) for s in t])
    np.testing.assert_allclose(cmd,expected,rtol=0,atol=1e-12)
    np.testing.assert_allclose(xyz,expected,rtol=0,atol=2e-5)
    np.testing.assert_allclose(target['q_xyzw'],np.tile([0,0,0,1],(len(t),1)),atol=1e-6,rtol=0)
    v=np.diff(xyz[:,1].astype(float))/.005;acc=np.diff(v)/.005
    assert max(abs(v))<3.001 and max(abs(acc))<15.45
    return dict(lateral_range_m=float(np.ptp(xyz[:,1])),max_speed_m_s=float(abs(v).max()),max_accel_m_s2=float(abs(acc).max()),
                max_tracking_error_m=float(abs(xyz-expected).max()))

def audit(d,route,arm,folder):
    path=Path(folder)/(route['clip_id']+'-'+arm);assert (path/'end.txt').is_file()
    ph=nps(path/'physics/trajectory.npz');target=nps(path/'physical-target.npz');act=nps(path/'actors.npz');fr=read(path/'branch.json')['frames'];rec=read(path/'branch.json')['applied']
    t=ph['time_s'];at=act['time_s'];np.testing.assert_allclose(t,np.arange(481)/200,rtol=0,atol=1e-9);np.testing.assert_array_equal(t,target['time_s'])
    dt=target_curve(d,route,target,arm=='static')
    np.testing.assert_allclose(at,np.arange(120)/50,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(act['joint_target'],ph['joint_target_issued_rad'][0,1:]);np.testing.assert_array_equal(act['body_request'],ph['body_command_m_s_rad_s'][0,1:])
    assert len(fr)==72 and len(rec)==120 and act['raw_actor'].shape==(120,12)
    w=read(path/'target-witness.json')
    assert w['usd']['kinematic'] and w['usd']['collision'] and w['usd']['shader_rgb']==d['target_rgb']
    assert len(w['rays'])==25
    for entry in w['rays']:
        for h in entry['hits']:
            assert h['hit'] and 'moving_target' in h['path'] and abs(h['distance']-h['expected_m'])<.002,(path,entry)
    view=make_view(d,route['scene_seed'])
    pos=ph['camera_position_m'][0];rot=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    xyz=target['measured_xyz'];p=route['probe'];truth=[];sensed=[];frozen=[]
    with np.load(path/'images.npz') as imgs:
        raw=imgs['raw'];rgb=imgs['enhanced']
        for i,row in enumerate(fr):
            c=(i+.5)/30;ms=row['exposure_ms'];tt=c+((np.arange(24)+.5)/24-.5)*ms/1000
            assert row['frame']==i and digest(raw[i])==row['raw_sha'] and digest(rgb[i])==row['enh_sha']
            # Времена оптической камеры вычисляются в том же порядке арифметики, что и в сборщике.
            tt=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
            pp=np.stack([np.interp(tt,t,xx) for xx in xyz.T],axis=1)
            assert digest(pp)==row['target_samples_sha']
            uu=ServoVision.find_box(rgb[i]);sensed.append(uu)
            obj=np.array([np.interp(c,t,col) for col in xyz.T]);cam=np.array([np.interp(c,t,col) for col in pos.T])
            geometry(d,view,obj);view.paint(cam,rot([c]).as_matrix()[0])
            x=np.where(view.ids==3)[1];truth.append(dict(area=len(x),x=float(x.mean()) if len(x) else None))
            view.paint(pos[0],rot([0.]).as_matrix()[0]);x=np.where(view.ids==3)[1];frozen.append(float(x.mean()) if len(x) else None)
    latest=-1;selected={};dropped={};yy=0.
    for k,r in enumerate(rec):
        assert r['tick']==k and r['issued_host']<=r['applied_host'] and digest(act['raw_actor'][k])==r['actor_sha']
        due=[]
        for i in range(72):
            if arm=='omit' and i==p:continue
            if arm.startswith('gap') and p<=i<p+int(arm[3:]):continue
            slot=math.ceil(((i+.5)/30+.010)*50-1e-8)
            if i==p:slot+=dict(lag1=1,lag2=2).get(arm,0)
            if slot==k:due.append(i)
        inc=max((i for i in due if i>latest),default=None)
        assert r['selected']==inc and due==r['released'] and r['older']==[i for i in due if i!=inc]
        for i in r['older']:dropped[i]=k
        if inc is not None:
            latest=inc;selected[inc]=k
            assert fr[inc]['complete_s']<=at[k]+1e-9
            if arm=='blind':assert r['u'] is None
            else:
                assert sensed[inc]==r['u']
                if sensed[inc] is not None:yy=float(np.clip(-2.4*(sensed[inc]-250.)/276.,-.7,.7))
        assert abs(r['yaw']-yy)<1e-9 and np.float32(yy).tobytes()==act['body_request'][k,2].tobytes()
    real=[g for g in truth if g['area']>=25];correct=sum(g['area']>=25 and u is not None and abs(g['x']-u)<=20. for g,u in zip(truth,sensed,strict=True))
    rm=Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]);root=pos-rm.apply(d['camera_offset_m'])
    tilt=np.rad2deg(np.arccos(np.clip(rm.as_matrix()[:,2,2],-1,1)))
    stats=dict(target=dt,frozen_camera_range_px=float(np.ptp([x for x in frozen if x is not None])),visible=len(real),correct=correct,
         mean_aim_error_px=float(np.mean([abs(g['x']-250.) for g in real])),min_root_height_m=float(root[:,2].min()),max_tilt_deg=float(tilt.max()))
    return dict(ph=ph,act=act,truth=truth,sensed=sensed,fr=fr,rec=rec,stats=stats,selected=selected,dropped=dropped,target=target)

