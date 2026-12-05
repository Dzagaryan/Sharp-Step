import json,os,sys,tarfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from portable import filter_rgb,restore_color,from_photon,preserve_photon_luminance
from validate import chroma_nlm,wavelet
from measure import CAMS,CACHE,LINEAR
BUDGETS=np.asarray([125,250,500,625,1250,2500,5000,10000,20000,40000,80000,160000])
def frame(f,i):
    a=np.frombuffer(f.extractfile(f'hdr_front/{i:06d}.jpeg').read(),'u1');x=cv2.cvtColor(cv2.imdecode(a,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return np.rint(255*cv2.resize(LINEAR[x],(384,256),interpolation=cv2.INTER_AREA)).clip(0,255).astype('u1')
def is_static(rgb):
    gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb];a=gray[0]
    pts=cv2.goodFeaturesToTrack(a,maxCorners=240,qualityLevel=.015,minDistance=5)
    if pts is None or len(pts)<24:return False
    cfg=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
    for b in gray[1:]:
        nxt,s,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**cfg);back,t,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**cfg)
        ok=s[:,0].astype(bool)&t[:,0].astype(bool)&(np.linalg.norm(back[:,0]-pts[:,0],axis=1)<=.5)
        if ok.sum()<24 or ok.mean()<.8:return False
        ds=np.linalg.norm(nxt[ok,0]-pts[ok,0],axis=1)
        if np.median(ds)>.2 or np.percentile(ds,90)>.45 or np.median(np.abs(b.astype('i2')-a))>2:return False
    return True
def calibrate(seq):
    s=[];y=[]
    for a,b in zip(seq[:-1],seq[1:]):
        avg=(a.astype('f4')+b)/2.
        mono=cv2.cvtColor(avg,cv2.COLOR_RGB2GRAY)
        dx=cv2.Sobel(mono,-1,1,0,ksize=3,scale=.125);dy=cv2.Sobel(mono,-1,0,1,ksize=3,scale=.125)
        flat=np.hypot(dx,dy)<3.
        s.append((a.astype('f4')-b)[flat].ravel());y.append(avg[flat].ravel())
    delta=np.concatenate(s);mean=np.concatenate(y);centers=[];sig=[]
    for lo in range(8,248,24):
        mask=(mean>=lo)&(mean<lo+24)
        if mask.sum()>=64:
            values=delta[mask];mad=np.median(np.abs(values-np.median(values)))
            sig.append(np.hypot(.125,mad/(.67448975*np.sqrt(2))))
            centers.append(np.median(mean[mask]))
    if len(centers)<3:return None
    model=np.sqrt(np.array(centers)[:,None]*255/BUDGETS+9*(255/BUDGETS)**2)
    loss=np.mean(np.square(np.log(np.array(sig)[:,None]/model)),axis=0);j=loss.argmin()
    return dict(effective=int(BUDGETS[j]),rmse_log_sigma=float(np.sqrt(loss[j])),bin_intensity=np.array(centers).tolist(),sigma=sig)
def errors(y,v):
    err=np.square(y-v.astype('f8'));return float(10*np.log10(65025/max(1e-12,err.mean())))
def one(tag):
    rows=[]
    with tarfile.open(CACHE/tag/'hdr_frames.tar') as f:
        for i in range(116,677,20):
            r=dict(frame=i,geometry=False,calibration=False);rows.append(r)
            guard=[frame(f,i+j) for j in (-4,-2,2,4)]
            if not is_static(guard):continue
            r['geometry']=True
            x=frame(f,i);others=[frame(f,i+j) for j in (-3,-1,1,3)];refs=dict(mean=np.mean(others,axis=0),median=np.median(others,axis=0))
            fixed=filter_rgb(x,1000,20);out=dict(photon2500=fixed,fixed2500=restore_color(fixed))
            earlier=[frame(f,i+j) for j in (-12,-10,-8)]
            cal=calibrate(earlier) if is_static(earlier) else None
            if cal:
                r.update(calibration=True,sensor=cal);b=cal['effective'];p=filter_rgb(x,b*8/20,20)
                out.update(photon=p,fixed=restore_color(p),adaptive=from_photon(p,b),light_only=from_photon(p,b,False),
                    nlm_ab_exact=chroma_nlm(p),wave_exact=preserve_photon_luminance(wavelet(p),p))
                np.testing.assert_array_equal(cv2.cvtColor(out['adaptive'],cv2.COLOR_RGB2GRAY),cv2.cvtColor(p,cv2.COLOR_RGB2GRAY))
                r['adaptive_changed']=bool(np.any(p!=out['adaptive']))
            r['quality']={k:{m:errors(truth,v) for m,v in out.items()} for k,truth in refs.items()}
    (HERE/f'{tag}.json').write_text(json.dumps(rows,indent=1)+'\n');print(tag,flush=True)
def lane(i):
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    for tag in CAMS[i::3]:one(tag)
def analyze():
    result={};n=static=cal=0
    for tag in CAMS:
        rr=json.loads((HERE/f'{tag}.json').read_text());n+=len(rr)
        ok=[r for r in rr if r['geometry']];cc=[r for r in ok if r['calibration']];static+=len(ok);cal+=len(cc)
        def dif(data,m,n):return {ref:float(np.mean([r['quality'][ref][m]-r['quality'][ref][n] for r in data])) for ref in ('mean','median')} if data else None
        result[tag]=dict(assigned=len(rr),still=len(ok),calibrated=len(cc),budgets=[r['sensor']['effective'] for r in cc],rmse=[r['sensor']['rmse_log_sigma'] for r in cc],
           changed=sum(r.get('adaptive_changed',False) for r in cc),fixed2500_vs_photon2500=dif(ok,'fixed2500','photon2500'),
           comparisons={m:dif(cc,'adaptive',m) for m in ('photon','fixed','light_only','nlm_ab_exact','wave_exact')})
    (HERE/'results.json').write_text(json.dumps(dict(assigned=n,still=static,calibrated=cal,missions=result),indent=1)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='run':
        with ProcessPoolExecutor(3) as p:list(p.map(lane,range(3)))
    else:analyze()
