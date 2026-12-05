import json
import sys
import joblib
import numpy as np
from bank import HERE
from fit import read,event_truth
from study import legacy,precompute,mids,metrics,mean,summ,write
split=sys.argv[1]
primary=json.loads((HERE/'frozen.json').read_text())['selected']
b=read(split);old=legacy(split);model=joblib.load(HERE/'models/174.joblib')
nom,direct,diff,stats=precompute(model,b,old,split);y,z=event_truth(b);out={}
for i,h in enumerate((20,50)):
    key=str(h);d=diff[primary[key]['response']]
    pool=mids(nom,direct,d,old[0]);pr=primary[key]['baseline']
    if split=='validation':
        err={k:mean(metrics(y[:,i],z[:,i],m[:,i],d[:,i])[0]['midpoint_epe']) for k,m in pool.items()}
        best=min(err,key=err.get)
        out[key]=dict(selected=best,validation_midpoint_errors=err)
    else:
        best=json.loads((HERE/'midpoint-frozen.json').read_text())[key]['selected']
        one,_=metrics(y[:,i],z[:,i],pool[best][:,i],d[:,i]);base,_=metrics(y[:,i],z[:,i],pool[pr][:,i],d[:,i])
        out[key]=dict(selected=best,baseline=pr,midpoint=summ(one['midpoint_epe']),matched_gain=summ(one['gain']),
                      oracle_with_own_center=summ(one['oracle_response_gain']),read_vs_best_general_prior=summ(base['blind']-one['informed']))
write('midpoint-frozen.json' if split=='validation' else 'test/midpoint-check.json',out)
