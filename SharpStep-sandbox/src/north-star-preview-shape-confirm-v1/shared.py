"""Bindings to the immutable development camera and forecast."""
import json,sys,importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
H=Path(__file__).resolve().parent;R=H.parent
MAP=R/'north-star-fast-turn-preview-map-transfer-dev-v1'
OLD=R/'north-star-fast-turn-preview-physics-dev-v1'
OPT=R/'north-star-fast-turn-preview-optics-dev-v1'
sys.path[:0]=[str(MAP),str(OPT)]
from measure import compare_geometry,relative,get_receipt,ServoMotion,W,sha,read,write
from operator_map import forecast,subposes,prepare,apply,check
from imaging import geometry,TileNoise,fast_sharp,filter_rgb_exact,render
from motion_pilot import projected_pixels
D=read(H/'design.json')
WEIGHTS=dict(np.load(W))
BRANCH=('keep','zero','reverse')
def archive(path):
    with np.load(path) as z:return dict(z)
def first(x,y,t):
    present=np.flatnonzero(np.any(x!=y,axis=tuple(range(1,x.ndim))))
    return float(t[present[0]]) if present.size else None
def ports(src):
    z=archive(src/'physics/trajectory.npz'); obs=ServoMotion();j=ServoMotion()
    for i,t in enumerate(z['time_s']):
        im=z['imu'][0,i];q=z['joints'][0,i];co=z['contacts_n'][0,i]
        for s in [obs,j]:s.telemetry(t,im[:3],im[3:],q[:12],q[12:],co)
    for i,t in enumerate(z['joint_target_issued_s']):
        assert t==z['joint_target_available_s'][i]==z['body_command_available_s'][i]
        j.issued(t,z['body_command_m_s_rad_s'][0,i],z['joint_target_issued_rad'][0,i])
    return obs,j
def old_gated_ports(src):
    # Filled state exposes past through strict time-gated packet history.get. The original producer
    # also filters measurement time: independently test its exact numeric trace on development.
    return ports(src)
def physical_poses(z):
    t=z['time_s'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    rr=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    c=(np.arange(150)+.5)/30
    def at(u):
        x=u.ravel()
        return np.stack([np.interp(x,t,d) for d in p.T],axis=-1).reshape(*u.shape,3),rr(x).as_quat()[:,[3,0,1,2]].reshape(*u.shape,4)
    cp,cq=at(c); out=dict(center_s=c,center_position=cp,center_orientation=cq,frame_id=np.arange(150))
    for ms in (8,20):
        zz,w=render.quadrature(c,ms,48)
        pp,qq=at(zz)
        out.update({f'times_ms{ms}':zz,f'weights_ms{ms}':w,f'position_ms{ms}':pp,f'orientation_ms{ms}':qq,
                    f'start_ms{ms}':c-ms/2000,f'end_ms{ms}':c+ms/2000})
    return out
def archive_metric():
    out={};cases=read(OLD/'design.json')['clips'];scored=read(MAP/'results.json')['geometry']['early']
    for a in cases:
        clip=a['clip_id'];src=OLD/'physical'/clip;frames=read(src/'frames.json')['frames'];known=read(MAP/'scores'/(clip+'.json'))
        z=archive(src/'physics/trajectory.npz');ps=physical_poses(z);obs,_=ports(src);pkt=get_receipt(src)
        for fid in (48,49):
            f=frames[fid];c=f['center_s'];lock=f['lock_s']
            for m in (8,20):
                off=ps['times_ms'+str(m)][fid]-c;gold=relative(ps,m,fid)
                for name,packet in [('H',None),('HP',pkt)]:
                    tr=subposes(forecast(obs,c,lock,WEIGHTS,packet),off)
                    v=compare_geometry(tr,gold);ref=known['frames'][fid-48]['exposure'][str(m)]
                    assert sha(tr)==ref['outputs'][name]['pose']
                    np.testing.assert_allclose(v['w2_mse'],ref['geometry'][name]['w2_mse'],atol=1e-12,rtol=0)
                    out.setdefault((a['family'],m,name),[]).append(v['w2_mse'])
    rows={}
    for m in (8,20):
        rows[m]={}
        for name in ('H','HP'):
            fam=[np.sqrt(np.mean(v)) for (f,s,n),v in out.items() if s==m and n==name]
            mean=float(np.mean(fam))
            np.testing.assert_allclose(mean,scored[str(m)]['w2_mse'][name]['mean'],atol=1e-12,rtol=0)
            rows[m][name]=mean
    return dict(matches_all_saved_paths_and_w2=True,development_routes=9,early_centers=18,separate_head_checks=72,means=rows)
if __name__=='__main__':write(H/'development-equivalence.json',archive_metric())
