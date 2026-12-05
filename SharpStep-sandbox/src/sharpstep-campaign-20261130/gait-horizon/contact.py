import json
import pickle
import sys
import numpy as np
from data import H,ROOT,FEET,channel,write
from engine import load,names,inputs,make
def target(name,d):
    folder=ROOT/'cache/grandtour-exposure'/name
    t,*states=channel(folder,'anymal_state_state_estimator',['timestamp']+[f+'_state' for f in FEET])
    t-=channel(folder,'hdr_front',['timestamp'])[0][0]
    cut=d['cut'].ravel();a=cut+.100;b=cut+.200
    lo=np.clip(t.searchsorted(a,'right')-1,0,len(t)-1);hi=np.clip(t.searchsorted(b,'left'),0,len(t)-1)
    gap=np.r_[0,np.cumsum(np.diff(t)>.021)]
    good=(t[lo]<=a)&(t[hi]>=b)&(gap[lo]==gap[hi])
    y=[]
    for s in states:
        st=s.reshape(-1);evt=t[np.flatnonzero((st[:-1]==0)&(st[1:]==1)&(np.diff(t)<=.021))+1]
        y.append(evt.searchsorted(b,'left')>evt.searchsorted(a,'left'))
    return good,np.column_stack(y).astype('f4')
def datab(split):
    out={}
    for name in names('GT',split):
        d=load(name);g,y=target(name,d)
        out[name]=({m:inputs(d,m).reshape(len(g),-1)[g] for m in ['imu','amplitude','phase','shift']},y[g])
    return out
def run(stage):
    dest=H/'contact';dest.mkdir(exist_ok=True)
    if stage=='fit':
        tr=datab('train');va=datab('validation');opt={};sel={}
        ys=np.concatenate([y for x,y in tr.values()]);marg=ys.mean(0)
        for m in ('imu','amplitude','phase'):
            x=np.concatenate([x[m] for x,y in tr.values()]);opt[m]={}
            for name in ('ridge10','tree'):
                model=make(name).fit(x,ys)
                with (dest/(m+name+'.pkl')).open('wb') as fp:pickle.dump(model,fp)
                opt[m][name]=float(np.mean([np.mean((np.clip(model.predict(u[m]),.01,.99)-y)**2) for u,y in va.values()]))
            sel[m]=min(opt[m],key=opt[m].get)
        write(dest/'selection.json',dict(marginal=marg.tolist(),sel=sel,loss=opt))
    else:
        src=json.loads((dest/'selection.json').read_text());report={}
        for name in names('GT','holdout'):
            d=load(name);g,y=target(name,d);truth=y[g]
            scores={'marginal':float(np.mean((truth-np.array(src['marginal']))**2))}
            for m in ('imu','amplitude','phase','shift'):
                base='phase' if m=='shift' else m
                with (dest/(base+src['sel'][base]+'.pkl')).open('rb') as fp:model=pickle.load(fp)
                x=inputs(d,m).reshape(len(g),-1)[g];p=np.clip(model.predict(x),.01,.99)
                scores[m]=float(np.mean((p-truth)**2))
            report[name]=dict(n=len(truth),prevalence=truth.mean(0).tolist(),brier=scores)
        write(dest/'outcomes.json',report)
if __name__=='__main__':run(sys.argv[1])
