import json,os,sys,tarfile
from functools import lru_cache
import numpy as np,cv2,torch
from modules import HERE,ARMS,ev,module,write
from physical_network_pnp import follow
from restored_inputs import attitude,sequence
A=HERE.parent/'physical-task-audit'
sys.path.insert(0,str(A))
from sensors import CACHE,SPEC,read,frame
vis=module('mono_prior_registration',A/'visual.py')
vis.SIZE=np.array([384,216])
vis.normalized=lambda uv,k,d:cv2.undistortPoints(uv.astype('f8')[:,None],k,None).reshape(-1,2)

def observed(im):
    mask=np.zeros(im.shape,dtype='u1');mask[54:162]=255
    pts=cv2.goodFeaturesToTrack(im,600,.01,5,mask=mask)
    return np.empty((0,2),'f4') if pts is None else pts[:,0]

def solve(a,b,k,ref):
    if len(b):
        live=(b[:,1]>=54)&(b[:,1]<162)
        a,b=a[live],b[live]
    rr=vis.orientation(a,b,k,None)
    from scipy.spatial.transform import Rotation
    cam=Rotation.identity() if rr['pose'] is None else Rotation.from_rotvec(rr['pose'])
    return dict(ok=rr['pose'] is not None,n=len(a),support=rr['support'],model=rr['model'],
                errors={n:float(np.rad2deg((r.inv()*cam).magnitude())) for n,r in ref.items()})

def run(tag):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    sel=json.loads((HERE/'selection.json').read_text());light=sel['light']
    bank=ev.weights(841135,ARMS[3:])
    ca,cam=read(CACHE/tag,'hdr_front',['timestamp','sequence_id'])
    _,body=read(CACHE/tag,'anymal_imu',['timestamp','ang_vel'])
    sa,ext=read(CACHE/tag,'stim320_imu',['timestamp','ang_vel'])
    t0=cam['timestamp'][0];t=cam['timestamp']-t0
    body_t=body['timestamp']-t0;stim_t=ext['timestamp']-t0
    axes=np.array(json.loads((HERE.parent/'anymal-target-at-time/calibration.json').read_text())['body_to_camera'])
    omega=body['ang_vel']@axes.T
    stim=(frame(ca)*frame(sa).inv()).apply(ext['ang_vel'])
    K=np.array(ca['camera_info']['K']).reshape(3,3).astype(float);K[:2]/=4;K[:2,2]-=.375
    D=np.array(ca['camera_info']['D'])
    xmap,ymap=cv2.fisheye.initUndistortRectifyMap(K,D,np.eye(3),K,(480,320),cv2.CV_32FC1)
    X=xmap[52:268,48:432].copy();Y=ymap[52:268,48:432].copy()
    rowmap=np.rint(4*Y+1.5).astype(int)
    kk=K.copy();kk[0,2]-=48;kk[1,2]-=52
    with tarfile.open(CACHE/tag/'hdr_frames.tar') as tar:
        for j in (106,206,306,406,506,606):
            dst=HERE/'results/anymal'/tag/f'{j}.json'
            if dst.exists():continue
            ids=np.arange(j-3,j+11)
            assert np.all(np.diff(cam['sequence_id'][ids])==1) and np.max(abs(np.diff(t[ids])-.1))<.002
            raw=[]
            for i in ids:
                buff=tar.extractfile(f'hdr_front/{i:06d}.jpeg').read()
                img=cv2.imdecode(np.frombuffer(buff,'u1'),cv2.IMREAD_COLOR)
                small=cv2.resize(img,(480,320),interpolation=cv2.INTER_AREA)
                raw.append(cv2.cvtColor(cv2.remap(small,X,Y,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
            out=sequence(np.stack(raw),t[ids],body_t,omega,kk,light,11,bank,rowmap)
            ref={}
            for shift in [0.,-.005,.005]:
                rot=attitude(stim_t,stim,t[[j,j+10]]+shift);ref[str(shift)]=rot[0].inv()*rot[-1]
            ref['inverse']=ref['0.0'].inv()
            z={};same={};base=None
            for name in ARMS:
                video=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in out[name][3:]]
                p=observed(video[0]);idx,q=follow(video,p)
                z[name]={'own':solve(p[idx],q,kk,ref),'initial':len(p)}
                if base is None:base=p
                ti,v=follow(video,base)
                z[name]['same_init']=solve(base[ti],v,kk,ref)
                same[name]=(ti,v)
            common=sorted(set.intersection(*[set(v[0]) for v in same.values()]))
            for name,(ti,v) in same.items():
                lookup={a:i for i,a in enumerate(ti)}
                vv=v[[lookup[a] for a in common]]
                z[name]['same_final']=solve(base[common],vv,kk,ref)
            write(dst,dict(mission=tag,j=j,light=light,ms=11,zero=float(np.rad2deg(ref['0.0'].magnitude())),arms=z))
            print(tag,j,flush=True)

if __name__=='__main__':run(sys.argv[1])
