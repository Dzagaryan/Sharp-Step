import os
import time
import numpy as np
import model as m
from predict import proxy

modes=("S","J")
params={}
for stage in ("pre","post"):
    for mode in modes:
        with np.load(m.ROOT/"models"/(stage+"_"+mode+".npz")) as z:
            params[mode,stage]=[z[k] for k in ("mu","scale","w","b")]
times={f"{mode}/{stage}":[] for mode in modes for stage in ("pre","post")}
for spec in m.cases():
    c,s,feet,t,pos,q,info=m.load(spec)
    with np.load(m.ROOT/"predictions"/(spec["key"]+".npz")) as z:
        pred={k:z[k] for k in ("pre_S","pre_J","post_S_8","post_J_8","ms_S","ms_J","cutoff_pre_s","cutoff_post_8_s")}
    for i in range(len(c)):
        for stage,stamp in (("pre",pred["cutoff_pre_s"][i]),("post",pred["cutoff_post_8_s"][i])):
            for mode in (modes if i%2==0 else modes[::-1]):
                mu,scale,w,b=params[mode,stage]
                t0=time.perf_counter_ns()
                x,_,prior,active=m.features(s,feet,np.array([stamp]),mode)
                y=(np.einsum("ij,jk->ik",(x-mu)/scale,w,optimize=False)+b).reshape(-1,5,6)
                y=(y+prior).astype("f4");y[:,2]=0;y[~active]=0.
                if stage=="pre":
                    ms=2 if active[0] and proxy(y)[0]>=1.913800640424501 else 8
                elapsed=time.perf_counter_ns()-t0
                times[mode+"/"+stage].append(elapsed/1e6)
                reference=pred["pre_"+mode if stage=="pre" else "post_"+mode+"_8"][i]
                np.testing.assert_array_equal(y[0],reference)
                if stage=="pre":assert ms==pred["ms_"+mode][i]
out={}
for k,v in times.items():
    assert len(v)==2520
    out[k]={n:float(np.quantile(v,q,method="inverted_cdf")) for q,n in ((.5,"p50_ms"),(.95,"p95_ms"),(.99,"p99_ms"))}
    out[k]["n"]=len(v)
m.save(m.ROOT/"cpu.json",dict(affinity=sorted(os.sched_getaffinity(0)),summaries=out,exact_to_archive=True))
