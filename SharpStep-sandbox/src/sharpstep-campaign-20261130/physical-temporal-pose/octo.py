import json,os,sys,time
import cv2,numpy as np,torch
from scipy.spatial.transform import Rotation,Slerp
import h5py
import hdf5plugin
from modules import HERE,ARMS,data,ev,geo,write
from restored_inputs import sequence
from source_rgb import ride_info,windows,grab
from physical_network_pnp import compact,estimate

def lidar_ref(rig):
    with h5py.File(data.CACHE/'short/data.h5') as h:
        t=h['ouster/odom/t'][:];R=h['ouster/odom/map_T_lidart'][:,:3,:3]
        mount=rig['axes'][0]@h['calib/imgl_T_imu'][:3,:3].T@h['ouster/imgl_T_ouster'][:3,:3]
    return Slerp(t,Rotation.from_matrix(R)),Rotation.from_matrix(mount).inv()

def run(ride,lane,n):
    core=24+2*lane
    os.sched_setaffinity(0,{core,core+1});cv2.setNumThreads(1);torch.set_num_threads(2)
    bank=ev.weights(841135,ARMS[3:])
    d,_,rig,r,_=ride_info(ride)
    lights=[50,1000] if ride=='calibration' else [json.loads((HERE/'selection.json').read_text())['light']]
    lid=lidar_ref(rig) if ride=='calibration' else None
    for b,k,ii in list(windows(ride))[lane::n]:
        path=HERE/'results'/ride/f'{b}-{k}.json'
        if path.exists():continue
        L,R,tl,tr=grab(ride,b,k,ii)
        ref={str(s):geo.integral(d,tl[3]+s,tl[-1]+s,rig['axes'][0]) for s in [0.,-.005,.005]}
        ref['inverse']=ref['0.0'].inv()
        if lid:
            cert=lid[0]([tl[3],tl[-1]])*lid[1];ref['lidar']=cert[0].inv()*cert[1]
        out={}
        for light in lights:
            A,B=[sequence(im,ts,d['imu_t'],d['gyro']@rig['axes'][side].T,r['K'][side],light,8,bank)
                 for side,(im,ts) in enumerate([(L,tl),(R,tr)])]
            z={};same={};src=None
            for name in ARMS:
                left=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in A[name][3:]]
                right=cv2.cvtColor(B[name][3],cv2.COLOR_RGB2GRAY)
                if src is None:src=geo.landmarks(left[0],right,r)
                z[name],ids,q=estimate(left,right,r,src,ref)
                same[name]=(ids,q)
            common=sorted(set.intersection(*[set(v[0]) for v in same.values()]))
            for name,(ids,q) in same.items():
                pos={a:i for i,a in enumerate(ids)}
                qq=q[[pos[a] for a in common]]
                u=geo.pnp(src[0][common],qq,r['K'][0],r['size'])
                z[name]['same_final']=compact(u,ref)
            out[str(light)]=z
        write(path,dict(ride=ride,block=b,window=k,frames=len(ii),start=float(tl[3]),end=float(tl[-1]),
                        left_start=int(ii[0]),left_end=int(ii[-1]),zero_deg=float(np.rad2deg(ref['0.0'].magnitude())),
                        light=out))
        print(ride,b,k,flush=True)

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
