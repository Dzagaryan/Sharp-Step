"""All rate/delay mixtures and isolated-channel delivery tests on previously assigned VAL/TEST."""
import argparse
import hashlib
from itertools import product
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from train import reference
from streams import HERE, CHANNELS, StreamPredictor, Profile, predict_received

def configs():
    out={}
    for hz in product((10,50,200),(20,50,200),(10,50,200)):
        for delay,phase in product((0,5,20),(0,1)):
            p=Profile(*hz,delay,phase)
            key=f'{hz[0]}_{hz[1]}_{hz[2]}_d{delay}_p{phase}'
            out[key]=p
    for j,k in enumerate(CHANNELS):
        for lag in (5,20):
            for phase in (0,1):
                delays=[0.,0.,0.];delays[j]=float(lag)
                hz=(50,50,50)
                out[f'isolated_{k}_d{lag}_p{phase}']=Profile(*hz,0,phase,delays_ms=tuple(delays))
    return out

def metrics(y,truth):
    delta=y-truth
    v=np.sum(delta[:,:3]**2,axis=1);w=np.sum(delta[:,3:]**2,axis=1)
    return dict(v_rmse=float(np.sqrt(v.mean())),omega_rmse=float(np.sqrt(w.mean())))

def route_run(rid):
    pred=StreamPredictor(rid);centers=(np.arange(150)+.5)/30
    truth=reference(rid,centers)
    results={}
    def batch(mode,conf):
        vals={}
        for stage,when in [('pre',centers-.020),('post',centers+.012)]:
            active='B' if mode=='V' and stage=='pre' else mode
            y,ready,timeouts=pred.batch(active,when,centers,conf)
            wait_ms=np.maximum(0.,ready-when)*1000
            out=metrics(y,truth)
            out.update(wait_ms=float(wait_ms.mean()),wait_p95=float(np.quantile(wait_ms,.95,method='inverted_cdf')),timeouts=int(timeouts.sum()))
            vals[stage]=out
        return vals
    cmd=batch('A',Profile())
    for key,p in configs().items():
        results[key]={mode:batch(mode,p) for mode in ('B','V')}
    return rid,dict(commands=cmd,settings=results)

def difference(results,key,signal):
    if signal=='A':return np.array([r['commands']['post']['omega_rmse'] for r in results])
    return np.array([r['settings'][key][signal]['post']['omega_rmse'] for r in results])

def aggregate(rows):
    avg=lambda v:float(np.mean(v))
    sums={}
    for rid in (range(41,51),range(51,61)):
        routes=[rows[str(i)] for i in rid]
        split='VAL' if rid.start==41 else 'TEST'
        out={}
        for k in configs():
            group={}
            for mode in ('A','B','V'):
                src=[r['commands'] if mode=='A' else r['settings'][k][mode] for r in routes]
                group[mode]={stage:{m:avg([s[stage][m] for s in src]) for m in src[0][stage]} for stage in ('pre','post')}
            out[k]=group
        sums[split]=out
    return sums

def audit():
    p=StreamPredictor(51);p2=StreamPredictor(60)
    rng=np.random.default_rng(991764);checks=0;maxdiff=0.
    for model in (p,p2):
        for conf in [Profile(10,20,200,20,1),Profile(200,50,10,5,0),Profile()]:
            orig=model.source(conf)
            for mode in ('A','B','V'):
                for center in rng.uniform(.1,4.5,20):
                    for cutoff in (center-.02,center+.012):
                        # PRE is immediate for all working hypotheses.
                        m='B' if mode=='V' and cutoff<center else mode
                        y,info=model.predict(m,cutoff,center,conf)
                        ready=info['ready_s']
                        truncated={}
                        for k,(ts,h,v) in orig.items():
                            mask=h<=ready+1e-11
                            truncated[k]=ts[mask],h[mask],v[mask]
                        y2=predict_received(m,ready,center,truncated)
                        if m=='A':y3=predict_received(m,ready,center,{k:truncated[k] for k in ('body','target')});np.testing.assert_array_equal(y,y3)
                        maxdiff=max(maxdiff,float(np.max(np.abs(y2-y))))
                        np.testing.assert_array_equal(y,y2)
                        if m=='V':
                            threshold=cutoff-1.e-11
                            arrivals=[hh[t>=threshold][0] if (t>=threshold).any() else np.inf for t,hh,_ in (orig[k] for k in CHANNELS)]
                            assert abs(ready-min(cutoff+.025,max(cutoff,*arrivals)))<1.e-9
                        checks+=1
    return dict(native_cutoff_checks=checks,maximum_difference=maxdiff)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('output');a.add_argument('--workers',type=int,default=4);args=a.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        rows={str(r):rec for r,rec in ex.map(route_run,range(41,61))}
    out=dict(profiles=len(configs()),centers_per_route=150,pre_lock_ms=-20,post_readout_ms=12,
             route_rows=rows,means=aggregate(rows),audit=audit(),weights_sha256=hashlib.sha256((HERE/'weights.npz').read_bytes()).hexdigest())
    (HERE/args.output).write_text(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
