"""Equal-byte electronic probing of past illumination. Family-level common images, no future choice or motor packet."""
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import numpy as np
import cv2
from capture_hdr import H,P,read,scene_params,view,pose_query,exposure,sample_e,raw_from_e,lum,decoded,log_lum,S,MS
from controller import measured_rotation
from policies import K
sys.path.insert(0,str(H))
from score import stats,write
PAST=[4.,10.,4.,1000/60]
def capture(s):
    k=s['clip_id'];d=H/'dev'/k;out=H/'dev'/(s['family']+'-probe.npz')
    if out.exists():return
    with np.load(d/'prior.npz') as z:when=z['centers'][:4];ids=z['ids'][:4]
    with np.load(P/'confirmation/runs'/k/'zero/physics/trajectory.npz') as z:q=pose_query(z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0])
    b=s['packet']['apply_sim_s'];seed=s['scene_seed'];cam=view(s,q,b);sp=scene_params(seed)
    raw=[]
    for i,(c,ms) in enumerate(zip(when,PAST)):
        rad=exposure(cam,q,c,ms,b,sp)
        raw.append([raw_from_e(sample_e(v,ms,[seed,int(ids[i]),j,911]),1) for j,v in enumerate(rad)])
    np.savez_compressed(out,frames=np.array(raw),time=when,exposure=PAST,deadline=b-.020)
def intensity(img,ms):
    # Signed modulation is inferred from a robust statistic of well-exposed textured bright surfaces.
    y=lum(decoded(img,ms,1));return float(np.mean(np.percentile(y,[85.,90.,95.])))
def basis(t,ms,freq,last):
    t=np.array(t)-last
    if freq==0:return np.column_stack([np.ones(len(t)),t*4])
    damp=np.sinc(freq*np.array(ms)/1000)
    return np.column_stack([np.ones(len(t)),damp*np.cos(2*np.pi*freq*t),damp*np.sin(2*np.pi*freq*t)])
def estimate(vals,times,ms,targets):
    v=np.array(vals)/max(np.mean(vals),1.e-5);work=[]
    for hz in (0,100,120):
        X=basis(times,ms,hz,times[-1])
        penalty=np.eye(X.shape[1])*.004;penalty[0,0]=.0000001
        iv=np.linalg.inv(X.T@X+penalty)
        w=iv@X.T@v;res=v-X@w
        # Analytic leave-one-out penalizes unidentifiable fits. An equal phase/magnitude ridge regularizes aliases.
        loo=res/np.maximum(.03,1-np.diag(X@iv@X.T));s=np.mean(loo*loo)+.00055*sum(w[1:]**2)
        pred=np.maximum(.08,basis(targets,np.zeros(len(targets)),hz,times[-1])@w)*np.mean(vals)
        work.append((float(s),hz,pred))
    return min(work,key=lambda x:x[0])
def evalall(specs):
    groups={}
    for s in specs:
        d=H/'dev'/s['clip_id'];fam=s['family'];probe=H/'dev'/(fam+'-probe.npz')
        with np.load(probe) as z:br=z['frames'];ms=z['exposure'];time=z['time'];cut=float(z['deadline'])
        with np.load(d/'prior.npz') as z:fixed=z['frames'][:4]
        with np.load(d/'metrics.npz') as z:target=z['center']
        with np.load(d/'observed.npz') as z:truth=np.float32(z['reference']);raw=z['raw']
        group=groups.setdefault(fam,[]);row={}
        for l,name in enumerate(('uniform','window','shadow','flicker')):
            actual=np.array([np.mean(np.percentile(lum(v),[85,90,95])) for v in truth[l]])
            config={}
            for n,arr,du in [('fixed',fixed,np.full(4,8.)),('probe',br,ms),('matched_fixed',fixed,np.full(4,8.))]:
                keep=np.flatnonzero(time+du/2000+.008<=cut+1e-8)
                if n=='matched_fixed':keep=np.intersect1d(keep,np.flatnonzero(time+ms/2000+.008<=cut+1e-8))
                hist=[intensity(arr[i,l],du[i]) for i in keep]
                loss,hz,pred=estimate(hist,time[keep],du[keep],target)
                config[n]=dict(hz=hz,n=len(keep),abs_log=float(np.mean(abs(np.log1p(pred)-np.log1p(actual)))),pred=pred.tolist(),actual=actual.tolist())
            row[name]=config
        stable=[]
        for i in range(2):
            target_stable=log_lum(truth[1,i]);target_actual=log_lum(truth[3,i])
            stable.append([[float(-10*np.log10(np.mean((log_lum(decoded(raw[3,i,j],*setting))-g)**2))) for g in (target_actual,target_stable)] for j,setting in enumerate(S)])
        row['stable_vs_instant']=stable;group.append(row)
    metrics={name:{m:stats([np.mean([r[name][m]['abs_log'] for r in a]) for a in groups.values()]) for m in ('fixed','probe','matched_fixed')} for name in ('uniform','window','shadow','flicker')}
    for name in metrics:metrics[name]['probe_gain']=stats([np.mean([r[name]['fixed']['abs_log']-r[name]['probe']['abs_log'] for r in a]) for a in groups.values()])
    fields={}
    for j,name in enumerate(('instantaneous','electrical_cycle_mean')):
        profiles={}
        for k,a in groups.items():
            x=np.array([z['stable_vs_instant'] for z in a])[...,j]
            common=x.mean(0).max(1).mean();aware=x.max(2).mean()
            profiles[k]=[float(common),float(aware),float(aware-common),float(x[:,0,1].mean()/2+x[:,1,6].mean()/2),float(x[:,:,2].mean())]
        fields[name]=dict(zip(('best_common','best_by_branch','branch_value','fixed_short_long','fixed_period120'),[stats(v) for v in np.array(list(profiles.values())).T]))
    write(H/'dev/light-probe.json',dict(prediction=metrics,alternative_targets=fields,rows=groups))
def worker(payload):
    cpu,ss=payload;os.sched_setaffinity(0,{cpu})
    for s in ss:capture(s)
if __name__=='__main__':
    ss=read(P/'confirmation/design.json')['clips'][:36];keepers=ss[::3];cores=[2,4,6,7]
    with ProcessPoolExecutor(4) as pool:list(pool.map(worker,[(c,keepers[i::4]) for i,c in enumerate(cores)]))
    evalall(ss)
