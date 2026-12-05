from collections import defaultdict
import json,time
import numpy as np
import torch
from decoder import *
from data import cases

if __name__=='__main__':
    rawcase=next(cases('train'))
    c,i,img,prev,ref,pose=rawcase
    vanilla=SelectiveRestorer()
    fast=Fast()
    log={}
    coords=ex.paths(pose,CENTERS)
    for nt in [1,2,3]:
        torch.set_num_threads(nt)
        for name in ['reference','channels_last','halo']:
            times=[];stages=defaultdict(list)
            for rep in range(16):
                start=time.perf_counter_ns(); stamps=[]
                if name=='reference':
                    out=cal.apply(vanilla.net,vanilla.reg,img,pose,True)
                else:
                    base=filter_rgb(img,1000,20)
                    pts=core_predict(fast.net,fast.reg,img,base,coords,INDEX,halo=name=='halo',timers=stamps)
                    out=add_patches(base,INDEX,pts)
                cost=(time.perf_counter_ns()-start)/1e6
                if rep>=3:
                    times.append(cost)
                    for (k1,s1),(k2,s2) in zip(stamps,stamps[1:]):
                        stages[k2].append((s2-s1)/1e6)
            if name=='reference':
                orig=out
            diff=np.abs(out.astype('i2')-orig)
            log[f'{nt}-{name}']=dict(p50=float(np.median(times)),p95=float(np.quantile(times,.95)),
                max_error=int(diff.max()),mae=float(diff.mean()),fraction_changed=float((diff>0).mean()),
                stage_medians={k:float(np.median(v)) for k,v in stages.items()})
    (HERE/'profile.json').write_text(json.dumps(log,indent=2)+'\n')
    print(json.dumps(log,indent=1))
