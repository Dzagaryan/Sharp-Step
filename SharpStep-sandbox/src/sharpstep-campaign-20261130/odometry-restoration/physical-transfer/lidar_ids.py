"""Re-check the physical distance of actual initial feature IDs using independent stable LiDAR projections."""
from lidar_depth import zbuffer,filled,bind
from evaluator import gray,run_track
from physical_prior import *
def main():
    bind(3);d,rig=info('short');rows=[]
    with h5py.File(CACHE/'short/data.h5') as f:
        world_pose=lidar_world(f,rig);clock=f['ouster/t'][:];pc=f['ouster/range_pcl']
        def world(i):
            raw=pc[i].astype('f4')*.001;raw=raw[np.linalg.norm(raw,axis=1)>.3]
            q,r=world_pose([clock[i]]);c=raw@rig['cam_T_lidar'][:3,:3].T+rig['cam_T_lidar'][:3,3]
            return c@r[0].T+q[0]
        for w in read(P/'design.json')['short']:
            name=f"{w['block']}-{w['window']}"
            with np.load(P/'observations/short'/(name+'.npz')) as z:l=z['L'];t=z['lt'][0]
            idx=nearest(clock,t);cloud=[world(idx+j) for j in (0,-1,1)]
            for crop in ('central','lower'):
                k,fb,sl=crop_rig(rig,crop);g=gray(l[:,sl[0],sl[1]]);r=world_pose([t])
                zs=[zbuffer(r,c,k) for c in cloud];main_z,near=filled(zs[0]);neighbor=[filled(z) for z in zs[1:]]
                ok=near.copy();stable=np.zeros_like(ok)
                for z,valid in neighbor:stable|=valid&(abs(z-main_z)<np.maximum(.10,.04*main_z))
                ok&=stable
                pts=cv2.goodFeaturesToTrack(g[0],400,.008,5,mask=np.full((216,384),255,'u1'),blockSize=5)[:,0]
                tracked=run_track(g,pts,True);keep=np.isfinite(tracked[-1,:,0]);points=pts[keep]
                ij=np.rint(points).astype(int);xx,yy=ij.T;depth=np.where(ok[yy,xx],main_z[yy,xx],np.nan)
                arm=read(P/'scores/short'/(name+f'-{crop}-0.json'))
                assert len(depth)==len(arm['eligible_depth'])
                sdepth=np.array(arm['eligible_depth'],float);categories={k:m for k,m in [('all',np.isfinite(depth)),('near1',depth<1),('one_three',(depth>=1)&(depth<3)),('three_eight',(depth>=3)&(depth<8)),('far',depth>=8)]}
                out={}
                for reg,m in categories.items():
                    n=int(m.sum())
                    ds={}
                    for model in ['select','zt_dis','s']:
                        a,b=arm['methods'][model],arm['methods']['g']
                        ds[model]=dict(epe=float(np.sum((np.array(b['e'])-a['e'])[m])),ret=float(np.sum((np.array(a['ret'],float)-b['ret'])[m])))
                    out[reg]=dict(n=n,stereo_near=int((sdepth[m]<1).sum()),differences_to_gyro=ds)
                rows.append(dict(crop=crop,block=w['block'],window=w['window'],depth=out))
    write(P/'lidar-ids.json',rows)
if __name__=='__main__':main()
