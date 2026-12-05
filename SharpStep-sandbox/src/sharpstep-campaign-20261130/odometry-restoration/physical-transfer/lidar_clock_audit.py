from physical_prior import *
from evaluator import gray,run_track
def low_pose(f,rig):
    t=f['ouster/odom/t'][:];a=f['ouster/odom/map_T_lidart'][:]@np.linalg.inv(rig['cam_T_lidar']);sl=Slerp(t,Rotation.from_matrix(a[:,:3,:3]))
    def pose(ts):
        qs=np.clip(ts,t[0],t[-1]);return np.stack([np.interp(qs,t,a[:,i,3]) for i in range(3)],axis=1),sl(qs).as_matrix()
    return pose
def audit():
    bind(3);d,rig=info('short');k,fb,region=crop_rig(rig,'central');out=[]
    with h5py.File(CACHE/'short/data.h5') as f:
        fast=lidar_world(f,rig);smooth=low_pose(f,rig);rates={}
        for name in ('odom','hf_odom'):
            p=f['ouster/'+name+'/map_T_lidart'][:,:3,3];t=f['ouster/'+name+'/t'][:];v=f['ouster/'+name+'/lin_vel'][:]
            rates[name]=dict(fd_speed_p50_95_99=np.quantile(np.linalg.norm(np.diff(p,axis=0),axis=1)/np.diff(t),[.5,.95,.99]).tolist(),
                             reported_speed_p50_95_99=np.quantile(np.linalg.norm(v,axis=1),[.5,.95,.99]).tolist())
    prior=read(P/'prior.json')
    for w in read(P/'design.json')['short']:
        name=f"{w['block']}-{w['window']}"
        with np.load(P/'observations/short'/(name+'.npz')) as z:L=z['L'][:,region[0],region[1]];ts=z['lt']
        with np.load(P/'lidar-samples/central'/(name+'.npz')) as z:dep=z['ref']
        inp=Sensor(d,rig,ts,prior);pose=inp.query(ts)
        paths={'wheel':pose,'gyro':(np.zeros_like(pose[0]),pose[1]),'hf_LIO':fast(ts),'low_LIO':smooth(ts)}
        for offset in (-.03,-.01,.01,.03):paths[f'low_{offset}']=smooth(ts+offset)
        refs=[]
        for i,j in enumerate((0,6)):
            ims=gray(L[j:j+2]);pt=cv2.goodFeaturesToTrack(ims[0],350,.008,5,blockSize=5)[:,0]
            xy=run_track(ims,pt,True)[-1];ii=np.rint(pt).astype(int);depth=dep[i,ii[:,1],ii[:,0]]
            ok=np.isfinite(depth)&np.isfinite(xy).all(1);pt=pt[ok];depth=depth[ok];xy=xy[ok]
            rays=np.column_stack(((pt[:,0]-k[0,2])/k[0,0],(pt[:,1]-k[1,2])/k[1,1],np.ones(len(pt))))
            e={}
            for m,(p,r) in paths.items():
                target=(r[j+1].T@(r[j]@(rays*depth[:,None]).T+(p[j]-p[j+1])[:,None])).T
                uv=target@k.T;uv=uv[:,:2]/uv[:,2:];er=np.linalg.norm(uv-xy,axis=1)
                e[m]=dict(median_px=np.median(er),p90_px=np.quantile(er,.9),mean_px=np.mean(er))
            refs.append(e)
        def delta(q):
            po,rr=q;return np.einsum('tji,tj->ti',rr[:-1],np.diff(po,axis=0))
        out.append(dict(visual=refs,mm_hf_vs_low=1000*np.linalg.norm(delta(paths['hf_LIO'])-delta(paths['low_LIO']),axis=1).mean(),
                        mm_wheel_vs_low=1000*np.linalg.norm(delta(pose)-delta(paths['low_LIO']),axis=1).mean()))
    metric={m:{k:np.mean([v[k] for r in out for q in r['visual'] for arm,v in q.items() if arm==m]) for k in ('mean_px','median_px','p90_px')} for m in paths}
    write(P/'lidar-clock-audit.json',dict(velocity=rates,feature_motion=metric,mean_per_step_hf_minus_low_mm=np.mean([r['mm_hf_vs_low'] for r in out]),
            wheel_vs_low_mm=np.mean([r['mm_wheel_vs_low'] for r in out])))
if __name__=='__main__':audit()
