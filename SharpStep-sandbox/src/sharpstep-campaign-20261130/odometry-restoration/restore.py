"""Sensor and image estimators. Ground truth enters only the distinctly labelled oracle arms."""
import time
from common import *
from kinematics import streams
from fusion import RAYS
RAY=RAYS.astype('f4')
def relative(poses,j,k):
    p,r=poses
    return (r[k].T@r[j]).astype('f4'),(r[k].T@(p[j]-p[k])).astype('f4')
def project(poses,j,k,depth,need_depth=False,rotate_only=False):
    rot,trans=relative(poses,j,k)
    if rotate_only:trans.fill(0)
    # A homogeneous vector that retains depth in meters if multiplied by source depth.
    before=cv2.transform(RAY,rot)+trans/np.asarray(depth)[...,None]
    x=before[...,0]
    u=191.5-276.*before[...,1]/np.maximum(x,1e-4)
    v=107.5-276.*before[...,2]/np.maximum(x,1e-4)
    m=np.stack((u,v),axis=-1).astype('f4');m[x<=0]=-1.e4
    return (m,x*depth) if need_depth else m
def stereo(left,right,fallback):
    a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (left,right)]
    # OpenCV computes the consistency/speckle mask inside the native matcher.
    s=cv2.StereoSGBM_create(minDisparity=0,numDisparities=64,blockSize=5,P1=200,P2=800,
         preFilterCap=31,uniquenessRatio=8,speckleWindowSize=40,speckleRange=2,disp12MaxDiff=1,
         mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d=s.compute(a,b).astype('f4')/16.
    valid=d>1.
    depth=np.where(valid,27.6/np.maximum(d,1.),fallback).astype('f4')
    return depth,valid
def dis(current,past,prior=None):
    f=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    if prior is None:return GRID+f.calc(current,past,None)
    aligned=warp(past,prior)
    delta=f.calc(current,aligned,None)
    m=GRID+delta
    return m+warp(prior-GRID,m)
def visible(m,z,dep_prev):
    seen=warp(dep_prev,m)
    return inside(m)&(abs(seen-z)<(.025+.02*z))
def produce(frames,photons,mapping,direct=None):
    video=[frames[0]];pairs=[frames[0]];prior_maps=[];pri_conf=[];timing=[]
    for j in range(1,len(frames)):
        tic=time.perf_counter_ns()
        b,f=mapping(j,j-1),mapping(j-1,j)
        consistency=np.linalg.norm(b+warp(f-GRID,b)-GRID,axis=2)
        reliability=(np.exp(-.5*(consistency/1.25)**2)*inside(b)).astype('f4')
        maps=[b];conf=[reliability]
        for k,(m,c) in enumerate(zip(prior_maps[:2],pri_conf[:2]),start=2):
            maps.append(b+warp(m-GRID,b));conf.append(reliability*warp(c,b))
        total=frames[j].astype('f4');weight=np.ones(total.shape[:2],dtype='f4')
        for d in range(len(maps)):
            m,c=(maps[d],conf[d]) if direct is None else direct(j,j-d-1)
            aligned,w=normalized(frames[j],frames[j-d-1],m,c,photons)
            total+=w[...,None]*aligned;weight+=w
            if d==0:pairs.append(byte(total/weight[...,None]))
        video.append(byte(total/weight[...,None]))
        prior_maps,pri_conf=maps,conf
        timing.append((time.perf_counter_ns()-tic)/1.e6)
    return video,pairs,timing
def metric(image,sharp,depth):
    sq=(image.astype('f4')-sharp)**2
    near=depth<2
    mse=np.array([sq.mean((1,2,3)),sq[:,8:-8,8:-8].mean((1,2,3)),[(a[m]).mean() if m.any() else np.nan for a,m in zip(sq,near)]])
    with np.errstate(divide='ignore'):
        db=10*np.log10(255**2/mse)
    return [float(np.nanmean(x)) if np.isfinite(x).any() else None for x in (*db,*mse)]
def photo(raw,l,ms):return [optics.filter_rgb_exact(np.ascontiguousarray(v),l,ms) for v in raw]
def process(spec,start,light,ms,training,par,th,depfix):
    key=spec['clip_id'];field=f'raw_{light}_{ms}'
    with np.load(SRC/'images'/key/f'{start}.npz') as l, np.load(HERE/'data'/key/f'{start}.npz') as r:
        left=photo(l[field][-12:],light,ms);gray=[cv2.cvtColor(p,cv2.COLOR_RGB2GRAY) for p in left]
        right_ts=time.perf_counter_ns();right=photo(r[field],light,ms)
        right_cost=(time.perf_counter_ns()-right_ts)/12e6
        depth=r['depth'];ref=(r['reference_camera_xyz'],r['reference_camera_rot']);ts=r['centers']
        sharp=l['sharp'][1:];truth=l['truth'];n=int(l['n_all'])
        np.testing.assert_array_equal(ts,l['centers'][1:])
    with np.load(SRC/'motion'/(key+'.npz')) as z:
        tic=time.perf_counter_ns();odom,command,_=streams(z,par,th);est=odom.poses(ts);cmd=command.poses(ts)
        odom_cost=(time.perf_counter_ns()-tic)/1e6* (1/30)/(odom.t[-1]-odom.t[0])
    sd=[];sv=[];stime=[]
    for a,b in zip(left,right):
        tic=time.perf_counter_ns();d,m=stereo(a,b,depfix)
        sd.append(d);sv.append(m);stime.append((time.perf_counter_ns()-tic)/1e6)
    sd,sv=np.array(sd),np.array(sv)
    modes=([f'fixed{d}' for d in (1,2,4,8)] if training else
         ['dis','gyro','command','fixed','stereo','gyro_dis','fixed_dis','stereo_dis','oracle_pose_stereo',
          'encoder_true_depth','oracle_pose_fixed','oracle','oracle_dis','oracle_visible'])
    raw_metrics=metric(np.asarray(left),sharp,depth)
    rows={};flows={};samples={}
    def ref_map(j,k):
        m,ref_z=project(ref,j,k,depth[j],True)
        return m,visible(m,ref_z,depth[k]).astype('f4')
    refstep=[ref_map(j,j-1) for j in range(1,12)]
    for mode in modes:
        def make(j,k):
            if mode=='dis':return dis(gray[j],gray[k])
            d=(sd[j] if mode in ('stereo','stereo_dis','oracle_pose_stereo') else
               depth[j] if mode in ('oracle','oracle_visible','oracle_dis','encoder_true_depth') else
               float(mode[5:]) if training else depfix)
            pose=cmd if mode=='command' else ref if mode.startswith('oracle') else est
            m=project(pose,j,k,d,rotate_only=mode in ('gyro','gyro_dis'))
            return dis(gray[j],gray[k],m) if mode.endswith('_dis') else m
        vid,pair,cost=produce(left,light*ms/8,make,ref_map if mode=='oracle_visible' else None)
        error=[]
        for j,(r,v) in enumerate(refstep,1):
            m=make(j,j-1)
            e=np.linalg.norm(m-r,axis=2)
            v=v.astype(bool);near=v&(depth[j]<2)
            error.append([e[v].mean(),e[near].mean() if near.any() else np.nan,
                          np.linalg.norm(r-GRID,axis=2)[v].mean()])
        flows[mode]=[float(np.nanmean(a)) if np.isfinite(a).any() else None for a in np.array(error).T]
        row=dict(four=metric(np.array(vid),sharp,depth),pair=metric(np.array(pair),sharp,depth),cost_ms=cost)
        if not training:
            row['tracks']=measure_trajectories([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in vid],truth,n)
            samples[mode]=vid[6]
        rows[mode]=row
    valid=sv&(depth>0)
    near=depth<2
    diagnostics=dict(right_filter_ms=right_cost,stereo_ms=stime,odom_equivalent_ms=odom_cost,stereo_fraction=sv.mean(),
        near_share=near.mean(),near_stereo_fraction=sv[near].mean() if near.any() else None,
        depth_median_abs_m=np.median(abs(sd[valid]-depth[valid])),inv_depth_mae=np.mean(abs(1/sd[valid]-1/depth[valid])),
        near_depth_mae_m=abs(sd[valid&near]-depth[valid&near]).mean() if (valid&near).any() else None)
    if not training and key=='0031' and start==38 and light==200:
        np.savez_compressed(HERE/'fixed-example.npz',left=left[6],right=right[6],truth=sharp[6],
                         reference_depth=depth[6],observed_depth=sd[6],stereo_valid=sv[6],**samples)
    return dict(raw=raw_metrics,methods=rows,flows=flows,diagnostics=diagnostics)
