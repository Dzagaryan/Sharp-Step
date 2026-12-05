"""Проверка физического журнала и той же опубликованной оптической метрики на всех окнах."""
import importlib.util,json,math,sys
from pathlib import Path
from time import perf_counter
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from optics import D,ROOT,load,write
sys.path[:0]=[str(ROOT.parents[1]/'restoration'),str(ROOT.parents[1])]
from evaluate_feature_tracks import reference_tracks,follow_tracks
from paired_benchmark import CameraTrack
def optical_range(camera,centers,ms,focal):
    offsets=np.linspace(-.5,.5,5)*ms/1000
    pos,rot=camera((centers[:,None]+offsets).ravel())
    pos=pos.reshape(-1,5,3);rot=rot.reshape(-1,5,3,3)
    u,v=np.meshgrid(np.array([.25,.50,.75])*383,np.array([.25,.50,.75])*215)
    rays=.75*np.column_stack((np.ones(9),(191.5-u.ravel())/focal,(107.5-v.ravel())/focal))
    world=pos[:,2,None,:]+np.einsum("tij,pj->tpi",rot[:,2],rays)
    local=np.einsum("tkpj,tkji->tkpi",world[:,None,:,:]-pos[:,:,None,:],rot)
    assert local[...,0].min()>0
    proj=focal*local[:,:,:,1:]/local[:,:,:,:1]
    diam=np.linalg.norm(proj[:,:,None]-proj[:,None,:],axis=-1).max(axis=(1,2))
    return np.quantile(diam,.9,axis=1)/2
cv2.setNumThreads(1)
M=['sharp','raw8','clean8','sharpnoise8','raw20','clean20','sharpnoise20','fast0','fastG']
def metric(held,err,mask):
    x=np.clip(np.nan_to_num(err[-1,mask]/2.,nan=2),0.,2.)
    return dict(epe_px192=float(x.mean(dtype='f8')),retention=float(held[-1,mask].mean()))
def health(key,z,scene):
    with np.load(ROOT/'physical'/key/'native-events.npz') as a:
        t=a['sim_s'];np.testing.assert_array_equal(t,z['time_s']);np.testing.assert_allclose(np.diff(t),.005,rtol=0,atol=1e-12)
        assert len(t)==1001 and len(a['motor_s'])==250
        for k in ('imu_clock_s','imu_last_updated_s'):
            np.testing.assert_allclose(np.diff(a[k]),.005,rtol=0,atol=2e-6)
        np.testing.assert_array_equal(np.diff(a['step_index']),np.ones(1000));np.testing.assert_allclose(np.diff(a['motor_s']),.02,rtol=0,atol=1e-9)
        for k,field in [('joint_applied','joint_target_issued_rad'),('body_request','body_command_m_s_rad_s')]:np.testing.assert_array_equal(a[k],z[field][0,1:])
        assert np.all(a['motor_applied_host_s']>=a['motor_issued_host_s']) and (np.diff(a['observed_host_s'])>0).all() and a['raw_actor'].shape==(250,12)
        cmd=a['body_request'];raw=a['raw_actor'];assert np.all(np.isfinite(raw))
    cam=z['camera_position_m'][0];ori=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]])
    torso=cam-ori.apply(D['camera_offset_m']);angle=np.unwrap(np.arctan2(ori.as_matrix()[:,1,0],ori.as_matrix()[:,0,0]))
    vel=np.diff(torso,axis=0)/.005;used=ori[:-1].inv().apply(vel)
    local=(cam-np.array(scene['world_origin_m']))@np.asarray(scene['scene_to_world_R']);near=[]
    for ob in scene['objects']:
        gap=np.maximum(np.maximum(np.array(ob['min_m'])-local,local-np.array(ob['max_m'])),0.)
        near.append(float(np.linalg.norm(gap,axis=1).min()))
    return dict(imu_measurements=len(t),unique_physics_intervals=len(t)-1,motor_applied=250,actual_12d_changes=int(np.any(np.diff(raw,axis=0)!=0,axis=1).sum()),
      joint_channels=z['joints'].shape[-1],contact_channels=z['contacts_n'].shape[-1],min_height_m=float(torso[:,2].min()),
      max_tilt_deg=float(np.rad2deg(np.arccos(np.clip(ori.as_matrix()[:,2,2],-1,1))).max()),heading_end_deg=float(np.rad2deg(angle[-1]-angle[0])),
      max_abs_heading_deg=float(np.rad2deg(np.abs(angle-angle[0])).max()),ground_distance_m=float(np.linalg.norm(np.diff(torso[:,:2],axis=0),axis=1).sum()),
      mean_forward_m_s=float(used[:,0].mean()),last_half_second_forward_m_s=float(used[-100:,0].mean()),peak_requested_forward_m_s=float(cmd[:,0].max()),peak_abs_requested_yaw_rad_s=float(abs(cmd[:,2]).max()),
      gyro_peak_deg_s=float(np.rad2deg(np.linalg.norm(z['imu'][0,:,:3],axis=1)).max()),min_camera_clearance_analytic_objects_m=near)
def evaluate(c):
    key=c['clip_id'];folder=ROOT/'images'/key
    raw={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in M}
    depth=np.load(folder/'depth.npy',mmap_mode='r');z,pose=load(key);st=health(key,z,json.loads((folder/'scene.json').read_text()))
    watch=np.load(folder/'frame-clock.npz');ids=watch['frame_id'];np.testing.assert_array_equal(ids,np.arange(150));centers=watch['center_s'];assert np.all(watch['last_gyro_time']<=watch['end20']+1e-10)
    path=CameraTrack(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
    pos,rot=pose(centers);rays={ms:optical_range(path,centers,ms,276) for ms in [8,20]}
    gray={k:[cv2.cvtColor(y,cv2.COLOR_RGB2GRAY) for y in x] for k,x in raw.items()}
    photo={}
    for k in M[1:]:
        metrics=[]
        for u,v in zip(raw[k],raw['sharp'],strict=True):
            err=(u.astype('f4')-v)**2
            val=[np.mean(q,dtype='f8') for q in [err,err[8:-8,8:-8]]];metrics.append([float(10*np.log10(255**2/x)) if x else None for x in val])
        photo[k]=metrics
    ws=[]
    for start in range(139):
        sl=slice(start,start+12);truth,found,_=reference_tracks(gray['sharp'][start],depth[sl],pos[sl],rot[sl],max_depth=1.)
        std=follow_tracks(gray['sharp'][sl],truth,2.) if truth.shape[1] else None
        keep=std[0][-1] if std is not None else np.zeros(0,bool);scores={}
        if keep.any():
            scores['sharp']=metric(*std,keep)
            for k in M[1:]:
                scores[k]=metric(*follow_tracks(gray[k][sl],truth,2.),keep)
        ws.append(dict(start=start,primary=start%12==0,ray8=float(rays[8][sl].mean()),ray20=float(rays[20][sl].mean()),detected=int(found),geometric=int(truth.shape[1]),support=int(keep.sum()),scores=scores))
    near_primary=[w for w in ws if w['primary']]
    assert len(ws)==139 and len(near_primary)==12
    (ROOT/'scores').mkdir(exist_ok=True)
    write(ROOT/'scores'/(key+'.json'),dict(clip=key,seed=c['seed'],profile=c['profile'],surface=c['surface'],native=st,frames=150,
        center_s=centers.tolist(),ray8=rays[8].tolist(),ray20=rays[20].tolist(),photo=photo,windows=ws))
if __name__=='__main__':evaluate(next(c for c in D['clips'] if c['clip_id']==sys.argv[1]))
