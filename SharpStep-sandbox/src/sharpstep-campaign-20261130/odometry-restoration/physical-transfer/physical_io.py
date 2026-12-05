from pathlib import Path
import os,json,sqlite3,sys,hashlib
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
PROJECT=P.parents[3];CACHE=PROJECT/'cache/octosense';BASE=P.parents[1]
os.environ['HDF5_PLUGIN_PATH']=str(PROJECT/'cache/jeplo-venv/lib/python3.11/site-packages/hdf5plugin/plugins')
import h5py
OPT_TO_FLU=np.array([[0,0,1.],[-1.,0,0],[0,-1.,0]])
def read(path):return json.loads(path.read_text())
def write(path,d):
    tmp=path.with_suffix('.tmp');path.parent.mkdir(exist_ok=True,parents=True)
    tmp.write_text(json.dumps(d,indent=1,allow_nan=False,default=lambda v:v.item())+'\n');tmp.replace(path)
def bind(i):
    os.sched_setaffinity(0,{(2,4,6,7)[i%4]});cv2.setNumThreads(1)
def nearest(t,q):
    i=np.searchsorted(t,q).clip(1,len(t)-1)
    return np.where(abs(t[i]-q)<abs(t[i-1]-q),i,i-1)
def info(ride):
    src=CACHE/('calibration-channels' if ride=='short' else 'holdout-channels')/'channels.npz'
    with np.load(src) as z:d=dict(z)
    native=d['resolution'];shape=(480,round(480*native[1]/native[0]))
    scale=np.diag([shape[0]/native[0],shape[1]/native[1],1.])
    k=[scale@d[side+'_intrinsics'] for side in ('left','right')];dist=[d[side+'_dist'] for side in ('left','right')]
    rtl=np.linalg.inv(d['right_to_left'])
    r1,r2,p1,p2,_,_,_=cv2.stereoRectify(k[0],dist[0],k[1],dist[1],shape,rtl[:3,:3],rtl[:3,3],alpha=0)
    maps=[cv2.initUndistortRectifyMap(k[i],dist[i],rr,pp,shape,cv2.CV_32FC1) for i,(rr,pp) in enumerate(((r1,p1),(r2,p2)))]
    with h5py.File(CACHE/'short/data.h5') as f:
        imu=f['calib/imgl_T_imu'][:];T=f['ouster/imgl_T_ouster'][:]
    rec=np.eye(4);rec[:3,:3]=r1
    return d,dict(shape=shape,maps=maps,R=r1,K=p1[:,:3],fB=-float(p2[0,3]),right_projection=p2,axes=r1@imu[:3,:3],cam_T_lidar=rec@T)
def crop_rig(rig,crop):
    x=48;y=(rig['shape'][1]-216)//2 if crop=='central' else rig['shape'][1]-216
    k=rig['K'].copy();k[0,2]-=x;k[1,2]-=y
    return k,rig['fB'],(slice(y,y+216),slice(x,x+384))
def plan():
    areas={'short':[4,23,42,61,80,99],'long':[50,122,202,265,350,465,602,726]};rows={}
    audit={}
    for ride,origins in areas.items():
        d,r=info(ride);items=[];overlap={}
        old=read(BASE/'physical-target-at-time/design.json')['calibration' if ride=='short' else 'holdout']['windows']
        prior=set(j for w in old for j in w['left'])
        old2=PROJECT/'runs/sharpstep-campaign-20261128/physical-pose/frames'
        poses=set()
        for p in old2.glob(f"{'calibration' if ride=='short' else 'holdout'}-left-*.npz"):
            with np.load(p) as z:poses|=set(z['frame_id'].tolist())
        for b,t in enumerate(origins):
            for j in range(4 if ride=='short' else 6):
                ts=t+(0.37 if ride=='short' else .173)+2*j+np.arange(12)/30.+d['left_t'][0]
                left=nearest(d['left_t'],ts);right=nearest(d['right_t'],d['left_t'][left])
                skew=np.max(abs(d['left_t'][left]-d['right_t'][right]))
                assert skew<.002 and len(set(left))==len(set(right))==12
                items.append(dict(ride=ride,block=b,window=j,left=left.tolist(),right=right.tolist(),max_skew_ms=1000*skew))
        rows[ride]=items;ids={k for w in items for k in w['left']}
        audit[ride]=dict(target_at_time_overlap=len(ids&prior),old_pose_overlap=len(ids&poses),n=len(ids),fB=r['fB'],width=r['shape'][0],height=r['shape'][1],K=r['K'].tolist(),force_range=[d['forces'].min(0).tolist(),d['forces'].max(0).tolist()])
    bag={}
    for p in sorted((PROJECT/'cache/jeplo').glob('*/rosbag.db3')):
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:bag[p.parent.name]=db.execute('select name,type from topics').fetchall()
    write(P/'design.json',rows);write(P/'inventory.json',dict(rides=audit,jeplo=bag))
def grab(path,ids,rig,eye):
    # Seek/decode original HEVC to native BGR then apply the same area shrink and calibrated rectification.
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]));out=[];chosen=set(ids)
    for i in range(ids[0],ids[-1]+1):
        if i in chosen:
            ok,im=cap.read();assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==i+1
            q=cv2.resize(im,rig['shape'],interpolation=cv2.INTER_AREA)
            out.append(cv2.cvtColor(cv2.remap(q,*rig['maps'][eye],cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
        else:assert cap.grab()
    cap.release();return np.stack(out)
def lane(i):
    bind(i);schedule=read(P/'design.json')
    for ride in ('short','long'):
        d,rig=info(ride)
        for w in schedule[ride][i::4]:
            out=P/'observations'/ride/f"{w['block']}-{w['window']}.npz"
            if out.exists():continue
            out.parent.mkdir(parents=True,exist_ok=True)
            L,R=[grab(CACHE/ride/f'img_{s}.mp4',w[s],rig,k) for k,s in enumerate(('left','right'))]
            tmp=out.with_suffix('.tmp.npz');np.savez(tmp,L=L,R=R,lt=d['left_t'][w['left']],rt=d['right_t'][w['right']],l=w['left'],r=w['right']);tmp.replace(out)
        print(ride,i,flush=True)
if __name__=='__main__':
    import multiprocessing
    cv2.setNumThreads(1)
    plan()
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(lane,range(4)))
