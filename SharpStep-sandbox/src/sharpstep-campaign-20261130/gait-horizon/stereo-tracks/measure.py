"""Score all feasible interior camera choices against a common checker on the last stereo pair."""
import itertools
import json
from pathlib import Path
import sys
import cv2
import numpy as np
H=Path(__file__).resolve().parent
G=H.parent
sys.path.insert(0,str(G.parent/'motion-guided-track/real-time-gaps'))
from assay import detect,truth,klt
from source import load,calibration
ARMS=['center','imu_rolling','amplitude_rolling','phase_rolling','shift_rolling','imu_precommit','phase_precommit','oracle']
START=[24,96,168,240,312,384]
def write(p,obj):p.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
def run(ride,bb):
    cv2.setNumThreads(1)
    d,_,_=load(ride);rig=calibration(d,ride)
    dest=H/'out';dest.mkdir(exist_ok=True)
    pp=[(1,*p,1) for p in itertools.product(range(3),repeat=4) if max(abs(np.diff((1,*p,1))))<=1]
    pp.sort(key=lambda p:(np.sum(abs(np.array(p)-1)),p));index={p:i for i,p in enumerate(pp)}
    result=[];traces={}
    with np.load(H/(ride+'-left.npz')) as l,np.load(H/(ride+'-right.npz')) as r,np.load(G/'evaluation'/(ride+'-'+str(bb)+'-traces.npz')) as estimates:
        for st in START:
            key=f'b{bb}-s{st}'
            images=l[key];other=r[key][:,0]
            a=detect(images[0,1]);b=detect(images[-1,1])
            ii=np.array(sorted(range(len(a[2])),key=lambda i:(-a[2][i].response,*a[2][i].pt,a[2][i].octave))[:96],int)
            x=a[0][ii];assert np.all(abs(l[key+'_time'][[0,5],1]-r[key+'_time'][:,0])<=.002)
            ref=truth(a,detect(other[0]),b,detect(other[1]),ii,rig['sign'])
            known=np.isfinite(ref).all(1);bank={(1,):x};xy=[]
            for path in pp:
                for j in range(1,6):
                    after=path[:j+1]
                    if after in bank:continue
                    prev=bank[path[:j]];good=np.isfinite(prev).all(1)
                    out=np.full_like(prev,np.nan)
                    q,ok=klt(images[j-1,path[j-1]],images[j,path[j]],prev[good],prev[good],True)
                    sel=np.flatnonzero(good)[ok];out[sel]=q[ok];bank[after]=out
                xy.append(bank[path])
            allxy=np.stack(xy);errors=np.linalg.norm(allxy-ref[None,:,:],axis=2)
            alive=np.isfinite(allxy).all(2);err=np.minimum(np.where(alive,errors,4.),4.)
            score=err[:,known].mean(1) if np.any(known) else None
            kept=(errors<=2)[:,known].mean(1) if np.any(known) else None
            # Enrolled clip IDs refer to starts at multiples of six, after shared history availability.
            which=np.flatnonzero(estimates['ids']==st//6)
            paths={}
            if len(which):
                paths={a:index[tuple(estimates[a+'_path'][which[0]].tolist())] for a in ARMS}
            else:paths['center']=index[(1,)*6]
            if known.any():paths['endpoint_oracle']=int(np.argmin(score))
            methods={m:dict(path=pp[ix],loss=float(score[ix]) if score is not None else None,ret=float(kept[ix]) if kept is not None else None,
                  delivered=int(alive[ix].sum()),right=int(np.sum((errors[ix]<=2)&known))) for m,ix in paths.items()}
            result.append(dict(st=st,n=len(x),references=int(known.sum()),eligible=bool(len(which)),methods=methods))
            traces[key+'_x']=x;traces[key+'_ref']=ref;traces[key+'_xy']=allxy
    traces['paths']=np.array(pp);np.savez_compressed(dest/f'{ride}-{bb}-points.npz',**traces)
    write(dest/f'{ride}-{bb}.json',result)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
