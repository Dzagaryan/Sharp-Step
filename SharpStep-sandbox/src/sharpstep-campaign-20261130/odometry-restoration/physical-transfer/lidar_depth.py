"""Cross-sensor reference from the original deskewed Ouster XYZ, local short bag only."""
from physical_prior import *
from scipy.ndimage import distance_transform_edt
import time
def zbuffer(camera_pose,world,k):
    p,r=camera_pose;q=(world-p[0])@r[0]
    q=q[q[:,2]>.20];y=(q@k.T);uv=np.rint(y[:,:2]/y[:,2:]).astype(int)
    ok=(uv[:,0]>=0)&(uv[:,0]<384)&(uv[:,1]>=0)&(uv[:,1]<216)
    z=np.full((216,384),np.inf,dtype='f4');np.minimum.at(z,(uv[ok,1],uv[ok,0]),q[ok,2]);return z
def filled(z):
    d,idx=distance_transform_edt(~np.isfinite(z),return_indices=True)
    return z[idx[0],idx[1]],d<=2
def metrics(z,sample,valid):
    ans={}
    for reg,mask in [('all',valid),('near1',valid&(z<1)),('one_three',valid&(z>=1)&(z<3)),('three_eight',valid&(z>=3)&(z<8)),('far',valid&(z>=8))]:
        good=mask&np.isfinite(sample);n=good.sum()
        ans[reg]=dict(returns=int(mask.sum()),matched=int(n),inv_abs=np.sum(abs(1/z[good]-1/sample[good]),dtype=float),
                      pred_near1=int((sample[good]<1).sum()),pred_lt3=int((sample[good]<3).sum()),
                      rel_abs=np.sum(abs(sample[good]-z[good])/z[good],dtype=float),
                      log_abs=np.sum(abs(np.log(np.maximum(.001,sample[good])/z[good])),dtype=float))
    return ans
def main():
    bind(0);d,rig=info('short');rows=[]
    with h5py.File(CACHE/'short/data.h5') as f:
        pose=lidar_world(f,rig);clock=f['ouster/t'][:];src=f['ouster/range_pcl']
        # Reconstruct the LiDAR world frame at its timestamp from the independent pose.
        def cloud(i):
            raw=src[i].astype('f4')*.001;raw=raw[(raw!=0).any(1)]
            p,r=pose(np.array([clock[i]]));cam_xyz=raw@rig['cam_T_lidar'][:3,:3].T+rig['cam_T_lidar'][:3,3]
            return cam_xyz@r[0].T+p[0]
        for w in read(P/'design.json')['short']:
            name=f"{w['block']}-{w['window']}";files=[P/'lidar-samples'/crop/(name+'.npz') for crop in ('central','lower')]
            while not all(p.exists() for p in files):time.sleep(.4)
            pack=[]
            for pp in files:
                with np.load(pp) as z:pack.append(dict(z))
            for j,t in enumerate(pack[0]['stamp']):
                i=nearest(clock,t);world=[cloud(int(i)+di) for di in (0,-1,1)]
                for crop,values in zip(('central','lower'),pack):
                    k=values['K'];p0=pose(np.array([t]));z=zbuffer(p0,world[0],k)
                    supports=[]
                    for other in world[1:]:
                        zr=zbuffer(p0,other,k);sz,valid=filled(zr)
                        with np.errstate(invalid='ignore'): supports.append(valid&(abs(sz-z)<=np.maximum(.10,.04*z)))
                    stable=np.isfinite(z)&(supports[0]|supports[1])
                    compare={s:metrics(z,values[s][j],stable) for s in ('ref','base','adv')}
                    sensitivity={}
                    for offset in (-.010,.010):
                        nz=zbuffer(pose(np.array([t+offset])),world[0],k);q,ok=filled(nz);good=stable&ok
                        sensitivity[str(offset)]=dict(n=int(good.sum()),inv_abs=np.sum(abs(1/z[good]-1/q[good]),dtype=float))
                    rows.append(dict(crop=crop,block=w['block'],window=w['window'],j=j,dt_ms=1000*(clock[i]-t),projected=int(np.isfinite(z).sum()),
                            stable=int(stable.sum()),metrics=compare,clock=sensitivity))
    write(P/'lidar-results.json',rows)
if __name__=='__main__':main()
