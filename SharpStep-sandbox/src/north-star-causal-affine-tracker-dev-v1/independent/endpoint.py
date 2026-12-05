"""Score model outputs with ground truth only after a complete causal track has been generated."""
import cv2,numpy as np
from inputs import inputs,rd,fp,HERE,B,P
def summarize(xy,valid,truth,selected):
    dist=np.linalg.norm(xy-truth[1:],axis=-1)
    error=np.minimum(np.where(valid[-1],dist[-1]/2.,2.),2.)
    retained=(valid&(dist<=1.5)).all(axis=0)
    return dict(epe=float(error[selected].mean(dtype='f8')),retained=int(retained[selected].sum()),n=int(selected.sum()))
def stock(seq,initial):
    xy=initial[:,None].copy();active=np.ones(len(initial),bool);history=[];ok=[]
    opts=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.002))
    for before,after in zip(seq,seq[1:]):
        p,a,_=cv2.calcOpticalFlowPyrLK(before,after,xy,None,**opts)
        back,b,_=cv2.calcOpticalFlowPyrLK(after,before,p,None,**opts)
        active&=a[:,0].astype(bool)&b[:,0].astype(bool)&(np.linalg.norm(back[:,0]-xy[:,0],axis=1)<=2.)
        history.append(p[:,0].copy());ok.append(active.copy());xy=p
    return np.stack(history),np.stack(ok)
def score_stock():
    cv2.setNumThreads(1);gap=0.;count=0;rows={}
    for spec in rd(P/'design.json')['clips']:
        clip=spec['clip_id'];truth,tags,signals,_,_=inputs(clip);family=spec['family'];br=spec['branch']
        old=rd(B/'results.json')['families'][family]['routes'][br]['groups']
        rr={}
        for key,raw in signals.items():
            frames=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in raw];xy,ok=stock(frames,truth[0])
            md={'F8':'photon8','S':'S','P':'P','sharp':'sharp'}[key];row={}
            for sub,mask in [('common',np.ones(len(tags),bool)),('board',tags==7)]:
                s=summarize(xy,ok,truth,mask);q=old[sub][md];e=abs(q['epe']-s['epe'])
                assert s['n']==q['eligible'] and s['retained']==q['retained']
                assert e<2e-6,(clip,key,sub,e)
                gap=max(gap,e);count+=1;row[sub]=s
            rr[key]=row
        rows[clip]=rr
    return dict(crosschecks=count,maximum_epe_difference=gap,rows=rows)
if __name__=='__main__':
    import json
    (HERE/'stock.json').write_text(json.dumps(score_stock(),indent=1,sort_keys=True)+'\n')
