from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from controller import H,capture,frame_indices,pose_query,view,heads,read,MID,F
from observations import rays,project,mirror_at
OLD=H.parents[2]/'runs/north-star-fast-turn-preview-physics-dev-v1'
def data(path):
    with np.load(path/'physics/trajectory.npz') as z:return {k:z[k].copy() for k in z.files}
def qpose(z):return pose_query(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
def landmark(s,z,xy):
    cut=s['packet']['apply_sim_s']-.020;_,old,now=frame_indices(cut);p=qpose(z);cam=view(s,p,cut+.020);pc,rc=p(np.array([now]));cam.paint(pc[0],rc[0])
    dep=mirror_at(cam.depth,xy);return (rays(xy)*dep[:,None])@rc[0].T+pc[0],cam
def score_pt(world,cam,query,t):
    p,r=query(np.array([t]));cam.paint(p[0],r[0]);ray=(world-p[0])@r[0];uv=project(ray);dz=mirror_at(cam.depth,uv)
    ok=(ray[:,0]>.02)&(uv[:,0]>=1)&(uv[:,0]<382)&(uv[:,1]>=1)&(uv[:,1]<214)&(abs(dz-ray[:,0])<=np.maximum(.025,.03*ray[:,0]))
    return uv,ok
def main():
    docs=read(OLD/'design.json');rows=[];raw={}
    offsets=np.array([-.02,0,.02,.035,.06,.12,.4])
    for s in docs['clips']:
        key=s['clip_id'];family=s['family'];branch=s['branch'];b=s['packet']['apply_sim_s'];cut=b-.02
        zero=data(OLD/'physical'/key);prefix=zero['time_s']<=cut+1e-9
        if key==docs['clips'][0]['clip_id']:
            dup=data(H/'authority'/key/'zero')
            for field in ['joints','contacts_n','camera_position_m','camera_orientation_wxyz','joint_target_rad']:np.testing.assert_array_equal(dup[field],zero[field])
        with np.load(H.parent/'command-to-landmark/data/dev'/(family+'.npz')) as prepared:
            st=branch+'_-20_55_';xy=prepared[st+'xy'];x=prepared[st+'x'];base=prepared[st+'base'][-1];g0=prepared[st+'goal']
            valid=prepared[st+'valid'];ids=np.flatnonzero(x[:,10].astype(bool));ids=ids if len(ids) else np.arange(len(x))
            idx=int(ids[np.argmin(((xy[ids]-MID)**2).sum(1))])
            truth,cam=landmark(s,zero,xy)
        paths={'zero':zero,'plus':data(H/'authority'/key/'plus'),'minus':data(H/'authority'/key/'minus')};uvs=[];poses=[];confirmed=[];record=[]
        for label,z in paths.items():
            for f in ['imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz']:np.testing.assert_array_equal(z[f][:,prefix],zero[f][:,prefix])
            qs=qpose(z);u,v=zip(*[score_pt(truth,cam,qs,b+t) for t in offsets]);uvs.append(np.stack(u));confirmed.append(np.stack(v));p,r=qs(b+offsets);poses.append((p,r))
            mt=z['joint_target_applied_s'];ii=np.argmin(abs(mt-cut));assert abs(mt[ii]-cut)<1e-8;cmd=z['body_command_m_s_rad_s'][0];basec=zero['body_command_m_s_rad_s'][0]
            dc=cmd-basec;rejected=np.arange(len(cmd))!=ii;np.testing.assert_array_equal(dc[rejected],0.)
            actual=z['joint_targets_applied_rad'][0] if 'joint_targets_applied_rad' in z else z['joint_target_rad'][0]
            if label!='zero':assert np.isclose(dc[ii,2],.3 if label=='plus' else -.3,atol=1e-6)
            record.append(float(dc[ii,2]))
        Q=np.stack(uvs);V=np.stack(confirmed)
        np.testing.assert_allclose(Q[0,3],g0,atol=2e-5)
        np.testing.assert_array_equal(V[0,3],valid)
        name=key+'_';raw.update({name+'q':Q,name+'visible':V,name+'xy':xy})
        err=(Q[:,3,idx,0]-xy[idx,0])/2
        influence=(Q[1,3,idx,0]-Q[2,3,idx,0])/.6
        diff_pose=[]
        for p,r in poses[1:]:
            ang=Rotation.from_matrix(poses[0][1].transpose(0,2,1)@r).magnitude()
            diff_pose.append(dict(cm=(np.linalg.norm(p-poses[0][0],axis=1)*100).tolist(),angle_deg=np.rad2deg(ang).tolist()))
        rows.append(dict(family=family,branch=branch,id=idx,target=xy[idx].tolist(),visible=V[:,3,idx].tolist(),doses=record,
           errors_px192=err.tolist(),response_native=float(influence),oracle_gain_px192=float(abs(err[0])-min(abs(err))),physical=diff_pose))
    np.savez_compressed(H/'authority/coordinates.npz',offsets=offsets,**raw)
    (H/'authority/results.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
