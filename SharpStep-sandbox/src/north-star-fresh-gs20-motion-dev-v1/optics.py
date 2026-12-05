"""Исходная камера и честные пары общей позы при 8 и 20 мс."""
import argparse,hashlib,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parents[1]/'control_gs'),str(ROOT.parent/'north-star-wall-clock-v1')]
import render
from tile_noise import TileNoise
from stream_restore_gs import FastGSDecoder,angular_pose
D=json.loads((ROOT/'design.json').read_text())
write=lambda p,x:p.write_text(json.dumps(x,indent=1,allow_nan=False,default=np.generic.item)+'\n')
cv2.setNumThreads(1)
def load(key):
    with np.load(ROOT/'physical'/key/'physics/trajectory.npz') as a:z={k:a[k] for k in a}
    t=z['time_s'];xyz=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
    rot=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    def lookup(ts):return np.stack([np.interp(ts,t,s) for s in xyz.T],axis=-1),rot(ts).as_matrix()
    return z,lookup
def single(key,folder,ids=None):
    c=next(v for v in D['clips'] if v['clip_id']==key);z,pose=load(key)
    t=z['time_s'];centers=(np.arange(150)+.5)/30;anch,axes=pose(centers[:1])
    view=render.Renderer.from_pose(anch[0],axes[0],c['scene_seed'],True)
    folder.mkdir(exist_ok=False,parents=True)
    ns={ms:TileNoise(c['scene_seed'],1000,'serial',pin=False) for ms in (8,20)}
    fast=FastGSDecoder();zero=np.zeros((5,6),dtype='f4')
    ids=list(range(150)) if ids is None else list(ids)
    names=['sharp','clean8','raw8','sharpnoise8','clean20','raw20','sharpnoise20','fast0','fastG','depth']
    arrays={k:np.lib.format.open_memmap(folder/(k+'.npy'),'w+',dtype='f4' if k=='depth' else 'u1',
            shape=(len(ids),216,384)+(() if k=='depth' else (3,))) for k in names}
    write(folder/'scene.json',view.scene);modes={}
    for ms in (8,20):
        times,weights=render.quadrature(centers,ms,D['subframes'])
        modes[ms]=(*pose(times.reshape(-1)),weights,times)
    gyro_idx=[]
    for j,i in enumerate(ids):
        mid=centers[i]
        p,u=pose(np.asarray([mid]))
        view.paint(p[0],u[0]);sharp=view.linear.astype('f8');arrays['sharp'][j]=render.to_uint8(sharp)
        arrays['depth'][j]=view.depth
        for ms,noise in ns.items():
            pp,rr,weights,times=modes[ms];h=len(weights);acc=np.zeros_like(sharp)
            for a,b,w in zip(pp[i*h:(i+1)*h],rr[i*h:(i+1)*h],weights,strict=True):
                view.paint(a,b);acc+=np.multiply(view.linear,w,dtype='f8')
            arrays['clean'+str(ms)][j]=render.to_uint8(acc)
            noise.prepare(i,ms);raw=noise.acquire(acc,i,ms);arrays['raw'+str(ms)][j]=raw
            noise.prepare(i,ms);arrays['sharpnoise'+str(ms)][j]=noise.acquire(sharp,i,ms)
            if ms==20:
                cut=mid+.010;ix=np.searchsorted(t,cut+1e-10,'right')-1;assert t[ix]<=cut+1e-10<t[ix+1]
                gyro_idx.append(ix);arrays['fast0'][j]=fast.restore(raw,zero);arrays['fastG'][j]=fast.restore(raw,angular_pose(z['imu'][0,ix,:3]))
    for a in arrays.values():a.flush()
    for n in ns.values():n.close()
    assert np.all(np.isfinite(arrays['depth'])) and np.all(arrays['depth']>0)
    np.savez(folder/'frame-clock.npz',frame_id=ids,center_s=centers[ids],start8=centers[ids]-.004,end8=centers[ids]+.004,
       start20=centers[ids]-.010,end20=centers[ids]+.010,sub8=modes[8][3][ids],sub20=modes[20][3][ids],
       weights=modes[20][2],last_gyro_idx=gyro_idx,last_gyro_time=t[gyro_idx],last_gyro=z['imu'][0,gyro_idx,:3])
    write(folder/'complete.json',dict(ids=ids,exposures=[8,20],subframes=len(modes[20][2])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key');p.add_argument('--out',type=Path,required=True);p.add_argument('--ids',type=int,nargs='+')
    a=p.parse_args();single(a.key,a.out,a.ids)
