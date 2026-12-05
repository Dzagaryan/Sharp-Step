"""Image-producing, offline optical measurement on each sealed real Go2 trajectory."""
import argparse,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from shared import (H,D,read,write,archive,geometry,render,fast_sharp,TileNoise,filter_rgb_exact,
                    ServoMotion,WEIGHTS,forecast,subposes,prepare,apply,check,sha,get_receipt,
                    relative,projected_pixels,compare_geometry)

def project(path,points):
    r=Rotation.from_rotvec(path[:,3:]).as_matrix()
    x=np.einsum('tpi,tij->tpj',points[None]-path[:,None,:3],r)
    return -138*x[:,:,1:]/x[:,:,:1],x[:,:,0]

def match(u,v):
    if not u.shape[1]:return None
    cost=[];per_ray=[]
    for i in range(u.shape[1]):
        mat=cdist(u[:,i],v[:,i],metric='sqeuclidean');a,b=linear_sum_assignment(mat)
        cost.append(float(mat[a,b].mean()))
        uu=u[:,i]-u[:,i].mean(axis=0);vv=v[:,i]-v[:,i].mean(axis=0)
        centered=cdist(uu,vv,metric='sqeuclidean');a,b=linear_sum_assignment(centered)
        per_ray.append(float(centered[a,b].mean()))
    return dict(w2_mse=float(np.mean(cost)),shape_mse=float(np.mean(per_ray)),centroid_mse=float(np.mean(np.sum((u-v).mean(axis=0)**2,axis=-1))))

def photo(img,sharp):
    d=(img.astype('f8')-sharp)**2
    return dict(full=float(10*np.log10(255**2/d.mean())),crop8=float(10*np.log10(255**2/d[8:-8,8:-8].mean())),rgb_sha=sha(img))
def front(sensor,lock):
    out={}
    for name,ch in sensor.channels.items():
        if not ch.records:continue
        n=int(np.searchsorted(ch.arrivals,lock+1e-12,side='right'));assert n
        out[name]=dict(n=n,measured=ch.measured[n-1],received=ch.arrivals[n-1],sha=sha(np.stack(ch.records[:n])))
    return out

def work(job):
    spec,cpu,out,bank,decision=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);check()
    clip=spec['clip_id'];src=H/'physical'/clip
    if not (src/'finished.txt').exists():
        write(out/(clip+'.json'),dict(clip=clip,rows=[],qualified=False));return clip
    if not decision['early']:
        write(out/(clip+'.json'),dict(clip=clip,rows=[],qualified=False));return clip
    pkt=get_receipt(src);fr=read(src/'frames.json')['frames']
    poses=archive(src/'shutter-poses.npz');nat=archive(src/'physics/trajectory.npz')
    pose,centers,pp,rr,renderer=geometry(H,spec);renderer.call=fast_sharp()
    sensor=ServoMotion();joint=ServoMotion();cursor=0;motor=0
    noise=TileNoise(spec['scene_seed'],1000,'serial',pin=False);early=decision['early']
    cov_u,cov_v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
    x0,y0=(np.rint(191.5+2*cov_u.ravel()).astype(int),np.rint(107.5+2*cov_v.ravel()).astype(int))
    samples=[];imagebank={};worldout={}
    for f in early:
        c=centers[f];lock=fr[f]['lock_s']
        assert fr[f]['center_s']==c and lock==np.floor((c-.020)*200+1e-8)/200
        irecords=nat['time_s'];mrecords=nat['joint_target_available_s']
        while cursor<len(irecords) and irecords[cursor]<=lock+1e-10:
            t=irecords[cursor];im=nat['imu'][0,cursor];q=nat['joints'][0,cursor];co=nat['contacts_n'][0,cursor]
            for port in [sensor,joint]:port.telemetry(t,im[:3],im[3:],q[:12],q[12:],co)
            cursor+=1
        while motor<len(mrecords) and mrecords[motor]<=lock+1e-10:
            assert mrecords[motor]==nat['joint_target_issued_s'][motor]==nat['body_command_available_s'][motor]
            joint.issued(mrecords[motor],nat['body_command_m_s_rad_s'][0,motor],nat['joint_target_issued_rad'][0,motor]);motor+=1
        receipt=pkt if pkt['sim_s']<=lock+1e-12 else None
        heads=dict(H=forecast(sensor,c,lock,WEIGHTS,None),HP=forecast(sensor,c,lock,WEIGHTS,receipt),J=joint.predict(c,lock,'C_joint'))
        assert sensor.last_valid and joint.last_valid
        np.testing.assert_array_equal(heads['H'],sensor.predict(c,lock,'S_joint'))
        assert not sensor.channels['cmd'].records and not sensor.channels['target'].records
        assert all(t['received']<=lock+1e-12 for t in front(joint,lock).values())
        r=dict(frame=f,center=c,lock=lock,received_s=pkt['sim_s'] if receipt else None,first_different_sensor_s=decision['cut'],
               channels=front(joint,lock),forecast_sha={k:sha(v) for k,v in heads.items()},exposures={})
        renderer.paint(pp[f],rr[f]);sharp=render.to_uint8(renderer.linear.astype('f8'));depth=renderer.depth[y0,x0].copy();ids=renderer.ids[y0,x0].copy()
        points=np.column_stack((np.ones(63),(191.5-x0)/276,(107.5-y0)/276))*depth[:,None]
        pts_world=pp[f]+points@rr[f].T
        worldout[f'world_{f}']=pts_world;worldout[f'center_ids_{f}']=ids
        imagebank[f'sharp_{f}']=sharp
        for m in [8,20]:
            offered,weights=render.quadrature(centers[f:f+1],m,48);ztime=offered[0];sp,sr=pose(ztime)
            np.testing.assert_array_equal(ztime,poses[f'times_ms{m}'][f]);np.testing.assert_allclose(sp,poses[f'position_ms{m}'][f],atol=1e-12,rtol=0)
            np.testing.assert_allclose(sr,Rotation.from_quat(poses[f'orientation_ms{m}'][f][:,[1,2,3,0]]).as_matrix(),atol=1e-12,rtol=0)
            gold=relative(poses,m,f);positions={k:subposes(v,ztime-c) for k,v in heads.items()};positions['truth']=gold
            linear=np.zeros((216,384,3),dtype='f8');visible=np.ones(63,bool);saw=[]
            for j,(p,q,w) in enumerate(zip(sp,sr,weights,strict=True)):
                renderer.paint(p,q);linear+=renderer.linear.astype('f8')*w
                local=(pts_world-p)@q;uv=[191.5,107.5]-276*local[:,1:]/local[:,:1]
                x,y=np.rint(uv).astype(int).T;inside=(local[:,0]>.1)&(x>=0)&(x<384)&(y>=0)&(y<216)
                idx=(y.clip(0,215),x.clip(0,383))
                ok=inside & (renderer.ids[idx]==ids) & (abs(renderer.depth[idx]-local[:,0])<=.035+.03*local[:,0])
                visible &= ok;saw.append(ok)
            noise.prepare(f,m);raw=noise.acquire(linear,f,m);photon=filter_rgb_exact(raw,1000,m)
            imagebank[f'raw_{f}_{m}']=raw;imagebank[f'photon_{f}_{m}']=photon
            orig_uv=projected_pixels(gold[None],1.)[0]
            visible_gold,_=project(gold,points[visible]);geometry_rows={}
            outputs={'raw':photo(raw,sharp),'photon':photo(photon,sharp)}
            for k,tr in positions.items():
                output=apply(photon,prepare(tr));imagebank[f'{k}_{f}_{m}']=output;outputs[k]=photo(output,sharp)
                uv=projected_pixels(tr[None],1.)[0];vv,_=project(tr,points[visible])
                geometry_rows[k]=dict(canonical=match(uv,orig_uv),visible=match(vv,visible_gold),trajectory_sha=sha(tr))
                m1=compare_geometry(tr,gold)
                np.testing.assert_allclose(m1['w2_mse'],geometry_rows[k]['canonical']['w2_mse'],atol=2e-12,rtol=0)
            rr0=dict(valid_rays=int(visible.sum()),total_rays=63,visible_ids=np.flatnonzero(visible).tolist(),rays_by_substep=[int(a.sum()) for a in saw],
                     shutter_open=c-m/2000,shutter_close=c+m/2000,geometry=geometry_rows,photo=outputs,integral_sha=sha(linear))
            r['exposures'][str(m)]=rr0
        samples.append(r)
    noise.close()
    np.savez(bank/(clip+'.npz'),**imagebank,**worldout)
    write(out/(clip+'.json'),dict(clip=clip,family=spec['family'],branch=spec['branch'],qualified=decision['qualified'],rows=samples))
    return clip
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('images',type=Path);p.add_argument('--cpus',default='0,2,4,6,8,10');v=p.parse_args()
    assert (H/'station-released.txt').exists();v.out.mkdir(parents=True,exist_ok=True);v.images.mkdir(parents=True,exist_ok=True)
    cs=list(map(int,v.cpus.split(',')));phys=read(H/'physics.json')
    with ProcessPoolExecutor(len(cs)) as pool:
        for c in pool.map(work,[(a,cs[i%len(cs)],v.out,v.images,phys['families'][a['family']]) for i,a in enumerate(D['clips'])]):print(c,flush=True)
