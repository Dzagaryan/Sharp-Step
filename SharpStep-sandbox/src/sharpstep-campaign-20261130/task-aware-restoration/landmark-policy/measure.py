from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys
import numpy as np
import cv2
from policy import HERE,RULES,TAGS,describe,fit,predict,inputs,apply
from experiment import gray,gaussian,filters,track,metrics,read,save,ahash,CORES
from evaluate_feature_tracks import follow_tracks
cv2.setNumThreads(1)

def samples(k,win):
    with np.load(HERE/'images'/f'{k:02}-{win}.npz') as f:
        ys=np.stack([gray(v) for v in f['photon']]);truth=f['all_truth'];field=f['field'][0]
    x=describe(ys[0],field,truth[0]);obs=[]
    for sigma in (0,1.,1.6):
        images=ys if not sigma else [gaussian(y,sigma) for y in ys]
        _,e=follow_tracks(images,truth,2.)
        obs.append(np.minimum(2.,np.nan_to_num(e[-1]*.5,nan=2.)))
    return x,np.stack(obs,axis=1)
def calibrate():
    xx=[];yy=[];ids=[]
    for k in range(1,41):
        for w in (38,98):
            x,y=samples(k,w);xx.append(x);yy.append(y);ids.extend([k]*len(x))
    X,R,route=np.concatenate(xx),np.concatenate(yy),np.array(ids)
    model=fit(X,R,route)
    cv={}
    for k in np.unique(route):
        train=route!=k;test=~train
        local=fit(X[train],R[train],route[train]);chosen=predict(local,X[test]);truth=R[test]
        cv[str(k)]=dict(n=int(test.sum()),chosen=np.bincount(chosen,minlength=3).tolist(),
            epe_gain=float(np.mean(truth[:,0]-truth[np.arange(len(chosen)),chosen])),
            oracle=float(np.mean(truth[:,0]-truth.min(axis=1))))
    save(HERE/'patch-calibration.json',dict(model=model,actual_landmark_pairs=len(X),leave_one_route_out=cv))
def window(k,w,split,model):
    p=HERE/'routes'/f'{k:02}-{w}.json'
    if p.exists():return
    with np.load(HERE/'images'/f'{k:02}-{w}.npz') as f:
        raw,photon,spec,ref=[f[s] for s in ('noisy','photon','candidate','sharp')]
        field=f['field'];truth={n:f[n+'_truth'] for n in ('all','near1')};mask=f['near1_sharp']
    built=[inputs(x,s,g,model) for x,s,g in zip(photon,spec,field)]
    simple={n:np.stack([filters(x)[n] for x in photon]) for n in ('g10','m3','bl')}
    bank=dict(noisy=raw,photon=photon,candidate=spec,sharp=ref,**simple)
    stats={};cache={}
    for name in [*bank,'g0',*RULES]:
        rgb=bank[name] if name in bank else np.stack([apply(s,c,name) for s,c in zip(spec,built)])
        graystack=np.stack([gray(v) for v in rgb]);h=ahash(graystack)
        if h not in cache:cache[h]=track(graystack,truth,mask)[0]
        stats[name]={**metrics(rgb,ref),**cache[h],'sha_gray':h}
        if name=='g0':assert stats[name]['sha_gray']==stats['photon']['sha_gray']
    save(p,dict(id=f'{k:02}',start=w,split=split,visible=int(truth['all'].shape[1]),methods=stats,
                detector_counts=[c[-1] for c in built]))
def lane(ix,split):
    os.sched_setaffinity(0,{CORES[ix]});cv2.setNumThreads(1)
    ids=range(1,41) if split=='train' else range(41,51)
    model=read(HERE/'patch-calibration.json')['model']
    for k in list(ids)[ix::3]:
        for w in (38,98):window(k,w,split,model)
        print(k,flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='fit':calibrate()
    else:
        if stage=='validation':assert (HERE/'FROZEN.json').exists()
        with ProcessPoolExecutor(3) as pool:list(pool.map(lane,range(3),[stage]*3))
