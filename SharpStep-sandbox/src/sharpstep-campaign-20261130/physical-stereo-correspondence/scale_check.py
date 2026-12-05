import os
from pathlib import Path
import numpy as np
import h5py,cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp
from source import HERE,CACHE,PROJECT,data,rig,read,write,nearest
from physical_vo import banks
from analyze_physical import stats

def main():
    cv2.setNumThreads(1);os.sched_setaffinity(0,{12});z=data('short');cal=rig(z)
    log=[];samples={};coverage={}
    with h5py.File(CACHE/'short/data.h5') as f:
        T=f['ouster/imgl_T_ouster'][:];rect=np.eye(4);rect[:3,:3]=cal['r1'];T=rect@T
        lo=f['ouster/odom/t'][:];pose=f['ouster/odom/map_T_lidart'][:];rot=Slerp(lo,Rotation.from_matrix(pose[:,:3,:3]));tc=f['ouster/t'][:]
        def lidar_at(t):
            a=np.eye(4);a[:3,:3]=rot(t).as_matrix();a[:3,3]=[np.interp(t,lo,col) for col in pose[:,:3,3].T];return a
        for w in read(HERE/'design.json')['short']['windows']:
            with np.load(HERE/'images/short'/(w['id']+'.npz')) as img:
                for j,i in enumerate((0,5)):
                    t=z['left_t'][w['left'][i]];s=int(nearest(tc,t));pts=f['ouster/range_pcl'][s].astype('f8')*.001
                    pts=pts[np.any(pts!=0,axis=1)];points=banks(img['left'][i],img['right'][j],cal)
                    for mode in ['compensated','static']:
                        transform=T@np.linalg.inv(lidar_at(t))@lidar_at(tc[s]) if mode=='compensated' else T
                        p=pts@transform[:3,:3].T+transform[:3,3];p=p[p[:,2]>.5]
                        uv=p@cal['K'][0].T;uv=uv[:,:2]/uv[:,2:]
                        mask=(uv>[-4,-4]).all(axis=1)&(uv<[388,220]).all(axis=1);p=p[mask];uv=uv[mask]
                        if not len(p):continue
                        tree=cKDTree(uv)
                        for radius in ([2,4] if mode=='compensated' else [2]):
                            for name in ['orb','global_all','grid']:
                                xyz,u=points[name];label=f'{mode}-{radius}/{name}';a=[];pool=samples.setdefault(label,[]);coverage.setdefault(label,[0,0]);coverage[label][0]+=len(u)
                                for X,neighbors in zip(xyz,tree.query_ball_point(u,r=radius)):
                                    if len(neighbors)<3:continue
                                    dep=p[neighbors,2];low,median,high=np.quantile(dep,[.1,.5,.9])
                                    if high-low>.15*median:continue
                                    pred=X[2];a.append([pred,median,pred/median,abs(pred/median-1),abs(1/pred-1/median)*(-cal['P'][1][0,3])])
                                pool.extend(a);coverage[label][1]+=len(a)
                                log.append(dict(window=w['id'],anchor=i,scan=s,dt_ms=float((tc[s]-t)*1000),key=label,n=len(a),n_stereo=len(u),per_anchor_median=np.median(a,axis=0).tolist() if a else None))
    table={}
    for k,v in samples.items():
        arr=np.asarray(v);a=np.array([r['per_anchor_median'] for r in log if r['key']==k and r['n']]);table[k]=dict(n_stereo=coverage[k][0],n=len(v),n_anchors=len(a),pooled_median=np.median(arr,axis=0).tolist() if len(arr) else None,
          median_anchor_median=np.median(a,axis=0).tolist() if len(a) else None,pooled_corr_log=float(np.corrcoef(np.log(arr[:,:2]).T)[0,1]) if len(arr)>1 else None)
    write(HERE/'scale-check.json',dict(columns=['stereo_z_m','laser_z_m','ratio','abs_relative_error','abs_disparity_residual_px'],table=table,anchors=log))
if __name__=='__main__':main()
