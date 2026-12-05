"""Causal one-tick image bearing stabilization. World geometry belongs to the optical renderer and scorer."""
from pathlib import Path
import hashlib
import json
import time
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent;L=H.parent/'command-to-landmark'
sys.path.insert(0,str(L))
from observations import MID,F,angular,extra_yaw,images,visual_pair,capture,measured_rotation
cv2.setNumThreads(1)
def read(path):return json.loads(path.read_text())
def pose_query(time_s,pos,quat):
    rot=Slerp(time_s,Rotation.from_quat(quat[:,[1,2,3,0]]))
    def query(u):
        assert np.min(u)>=time_s[0]-1e-10 and np.max(u)<=time_s[-1]+1e-10
        return np.column_stack([np.interp(u,time_s,col) for col in pos.T]),rot(np.clip(u,time_s[0],time_s[-1])).as_matrix()
    return query
def frame_indices(cut):
    centers=(np.arange(150)+.5)/30
    j=np.flatnonzero(centers+.004+.008<=cut+1e-10)[-1]
    return j,centers[j-1],centers[j]
def view(s,query,onset):
    p,r=query(np.array([onset-.15]))
    cam=capture.render.Renderer.from_pose(p[0],r[0],s['scene_seed'],True)
    cam.call=capture.fast_sharp()
    return cam
def pair_from_renderer(s,source,cut,onset):
    tt,pos,quat=map(np.stack,zip(*source))
    assert tt[-1]<=cut+1e-9
    j,old,now=frame_indices(cut)
    query=pose_query(tt,pos,quat);cam=view(s,query,onset)
    pp=images(cam,query,old,j-1,s['scene_seed']+411223);cc=images(cam,query,now,j,s['scene_seed']+411223)
    return pp,cc
def heads(s,old_image,current,tele,cut,current_yaw,packet,features=None,wrong_value=None):
    t,g,a,jp,jv,fo=map(np.stack,zip(*tele))
    assert t[-1]<=cut+1e-9
    frame,old,now=frame_indices(cut);end=cut+.055
    xy,past,live=visual_pair(old_image,current) if features is None else features
    cand=np.flatnonzero(live)
    if not len(cand):cand=np.arange(len(xy))
    idx=int(cand[np.argmin(((xy[cand]-MID)**2).sum(1))])
    it=t.searchsorted(cut+1e-10,'right')-1
    ij=(t[::4]+.020).searchsorted(cut+1e-10,'right')-1
    ft=(t[::2]+.005).searchsorted(cut+1e-10,'right')-1
    assert it>=0 and ij>=0 and ft>=0
    base=measured_rotation(t,g,now,end,cut)
    prev=measured_rotation(t,g,old,now,cut);res=xy-angular(prev,past);res[~live]=0
    rot=base@extra_yaw(now,end,cut,current_yaw-g[it,2])
    pure=angular(rot,xy);p0=pure+res*((end-now)/(now-old))
    im=np.column_stack([g,a])
    cond=np.r_[im[it],im[it]-im[max(0,it-4)],jp[::4][ij],jv[::4][ij],np.clip(fo[::2][ft],0,200),s['current_vx'],0.,current_yaw]
    x=np.column_stack([xy,(xy-MID)**2/100.,xy-past,res,p0-xy,live,np.tile(cond,(len(xy),1))])
    w={k:np.array(v) for k,v in read(L/'selection.json')['-20_55']['model'].items()}
    sensor=p0+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w']
    response=read(L/'conditional-weights.json')['-20_55']
    row=np.column_stack([np.ones(len(x)),(x[:,:2]-MID)/100.,x[:,11:23],x[:,23:47],x[:,47:51]/100.])
    def learned(dose):return np.clip(row*dose/np.array(response['scale']),-8,8)@np.array(response['coef'])
    def warped(dose):return angular(extra_yaw(now,end,cut+.020,dose-current_yaw),pure)-pure
    pred={'sensor':sensor,'late':sensor.copy()}
    if packet is not None:
        u=packet['yaw_rad_s']; bad=0. if np.isclose(u,current_yaw,atol=.01) else (-current_yaw if abs(u)<.01 else current_yaw)
        avg=np.mean([warped(k*abs(current_yaw)) for k in (-1,0,1)],axis=0)
        pred.update(plan=sensor+learned(u),wrong=sensor+learned(bad),simple=sensor+warped(u)-avg)
    if wrong_value is not None:pred['wrong']=sensor+learned(wrong_value)
    for i,dose in enumerate([-abs(current_yaw),0.,abs(current_yaw)]):pred['hyp'+str(i)]=sensor+learned(dose)
    scalar={k:float(v[idx,0]-xy[idx,0]) for k,v in pred.items()}
    return scalar,dict(index=idx,n=len(xy),last_xy=xy[idx].tolist(),previous_xy=past[idx].tolist(),
                  good_previous=bool(live[idx]),source_s=now,prior_s=old,finish_s=end,last_imu_s=float(t[it]),
                  last_joint_s=float(t[::4][ij]),last_force_s=float(t[::2][ft]),image_sha256=[hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in (old_image,current)])
def decide(mode,cut,s,current_yaw,receipts,source,tele,path,design):
    cfg=read(H/'selection.json')
    receipt=next((v for v in reversed(receipts) if v['sim_s']<=cut+1e-10),None)
    packet=None if receipt is None else receipt['packet']
    if mode=='late':assert packet is None
    if mode in ('plan','simple','wrong','feedforward'):assert packet is not None
    j,old,now=frame_indices(cut);end=cut+.055
    # For a single paired family this timestamp identifies the available frame regardless of the image.
    if mode=='feedforward':
        # The no-image head uses only old/new assigned yaw and the known frame clock.
        beta=np.asarray(cfg['ff_native_px']);u=packet['yaw_rad_s']
        predicted=float(np.dot(beta,[current_yaw*(end-now),u*.035]))
        meta=dict(source_s=now,finish_s=end,image_read=False)
    elif mode=='neutral':
        predicted=0.;meta=dict(source_s=now,finish_s=end,image_read=False)
    else:
        stamp=time.perf_counter_ns()
        pp,cc=pair_from_renderer(s,source,cut,cut+.020)
        expected_v=np.interp(cut,np.array(s['command_waypoints'])[:,0],np.array(s['command_waypoints'])[:,1])
        measured=dict(current_vx=float(expected_v))
        predicted_all,meta=heads(measured,pp,cc,tele,cut,current_yaw,packet)
        predicted=predicted_all[mode];meta.update(image_read=True,host_render_and_head_ms=(time.perf_counter_ns()-stamp)/1e6,
            hypotheses_native_px=predicted_all)
    g=cfg['px_native_per_rad_s'];options=np.array([0.,-.30,.30])
    delta=float(options[np.argmin(abs(predicted+g*options))])
    meta.update(mode=mode,predicted_error_native_px=predicted,response_px_per_rad_s=g,
        receipt=None if receipt is None else dict(sim_s=receipt['sim_s'],yaw=packet['yaw_rad_s']))
    return delta,meta
