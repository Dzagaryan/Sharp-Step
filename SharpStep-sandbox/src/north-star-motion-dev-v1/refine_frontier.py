"""Resolve the GS20 ≤0.6px sensor-only crossing with a one-millisecond sweep."""
import json
import numpy as np
from evaluate import HERE, fit, predict, projected_pixels
from latency_frontier import packed_sources, rows, prepared

if __name__=='__main__':
    old,new=packed_sources();e=.020;training=rows(old,e,True);validation=rows(new,e,False)
    targets=[projected_pixels(r[-1],1.) for r in validation];means={};by_seed={}
    for wait in range(41):
        row=[(None,[prepared(r,e,wait)]) for r in training];head=fit(row,'S_joint');errors=[]
        for r,target in zip(validation,targets):
            fv,prior,gold=prepared(r,e,wait);pose=predict(head,fv['S_joint'],prior)
            err=np.sqrt(np.mean(np.sum((projected_pixels(pose,1.)-target)**2,axis=-1)))*2
            errors.append(err)
        by_seed[str(wait)]={f'{r[0]}/{r[1]}':float(v) for r,v in zip(validation,errors)}
        means[str(wait)]=float(np.mean(errors))
    chosen=next((k for k,v in means.items() if v<=.6),None)
    end=0 if chosen is None else int(chosen);controller={}
    for phase in (0,10):
        dt=[]
        for _,p,ticks,_,c,_ in validation:
            if p!=phase:continue
            def use(lag):return ticks[np.searchsorted(ticks,c+.010+lag*.001+.003-1e-12)]
            dt.extend(1000*(use(end)-use(0)))
        d=np.array(dt);controller[str(phase)]={'mean_ms':float(d.mean()),'p5_ms':float(np.percentile(d,5)),'p95_ms':float(np.percentile(d,95)),
                                               'fraction_earlier':float(np.mean(d>1e-7))}
    result=dict(tolerance_native_pixel_rmse=.6,earliest_evaluated_S_wait_ms=chosen,earliest_evaluated_C_wait_ms=0,
                source='Same 6 archival train seeds and 10 GS validation seeds. Each wait has its own matched archived head.',
                mean_S_error_by_wait=means,by_seed_phase=by_seed,controller_mapped_conditional_saving=controller)
    (HERE/'latency-frontier-refined.json').write_text(json.dumps(result,indent=2)+'\n');print(chosen,controller)
