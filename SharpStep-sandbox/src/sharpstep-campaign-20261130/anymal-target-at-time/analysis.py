import json,sys
import numpy as np
from inputs import HERE,SPEC

def rows(tag):
    return json.loads((HERE/'routes'/(tag+'.json')).read_text())

def stats(r,field='errors'):
    have=[x[field] for x in r if field in x]
    return {k:dict(zip(('mean','p95'),map(float,(np.mean(v),np.quantile(v,.95)))))
            for k in have[0] for v in [np.concatenate([a[k] for a in have])]}

def choose():
    tag=list(SPEC['train'])[-1]
    scores=stats(rows(tag))
    def best(prefix):
        return min([k for k in scores if k.startswith(prefix)],key=lambda k:sum(scores[k].values()))
    sel=dict(visual=best(('vel','smooth','hom')),fusion=best('fusion'),validation=tag,scores=scores)
    (HERE/'selected.json').write_text(json.dumps(sel,indent=2)+'\n')

def summarize():
    sel=json.loads((HERE/'selected.json').read_text())
    names=['hold','vel1',sel['visual'],'pure',sel['fusion']]
    route={}
    for tag,alias in {**SPEC['train'],**SPEC['holdout']}.items():
        r=rows(tag);es=[x for x in r if x['eligible']];vs=[x for x in es if x['verified']]
        summary={}
        for field in ['errors','descriptor_errors','early_errors']:
            s=stats(r,field); summary[field]={k:s[k] for k in dict.fromkeys(names) if k in s}
        ds=np.concatenate([x['label_discrepancy'] for x in vs])
        summary.update(counts={**{k:sum(x.get(k,0) for x in r) for k in ['selected','closed','fb','agree','verified']},
                    'assigned_windows':len(r),'sensors':len(es),'verified_windows':len(vs)},
                    omit={k:sum(x.get('omit')==k for x in r) for k in set(x.get('omit') for x in r) if k},
                    min_actual_row_lead_ms=min(x['min_actual_row_lead_ms'] for x in vs),
                    schedule_error_max_ms=max(abs(x['time_error_ms']) for x in r),
                    gyro_age_ms=np.quantile([x['age_ms'] for x in es],[0,.5,1]).tolist(),
                    label_discrepancy=np.quantile(ds,[.5,.95]).tolist(),
                    gyro_vs_stim_deg={k:np.quantile([x[k] for x in es],[.5,.95]).tolist() for k in
                        ['reference_angle','gyro_ref_error','gyro_inverse_error']},
                    correct_direction=sum(x['gyro_ref_error']<x['gyro_inverse_error'] for x in es if x['reference_angle']>=1),
                    moving=sum(x['reference_angle']>=1 for x in es))
        route[alias]=summary
    agg={}
    alltags=list(SPEC['holdout'].values())
    boot=np.random.default_rng(3031).integers(0,len(alltags),(10000,len(alltags)))
    for field in ['errors','descriptor_errors','early_errors']:
        agg[field]={}
        for metric in ['p95','mean']:
            d={}
            for k in route[alltags[0]][field]:
                vals=np.array([route[alias][field][k][metric] for alias in alltags])
                d[k]=dict(value=float(vals.mean()),missions=vals.tolist())
                for baseline in [sel['visual'],'pure','hold']:
                    # Under early cap the visual measurement is identical; diagonal for pure uses early pure.
                    bf=field if baseline in route[alltags[0]][field] else 'errors'
                    base=np.array([route[alias][bf][baseline][metric] for alias in alltags])
                    gain=base-vals
                    d[k]['gain_from_'+baseline]={'mean':float(gain.mean()),'wins':int((gain>0).sum()),
                        'CI':np.quantile(gain[boot].mean(axis=1),[.025,.975]).tolist()}
            agg[field][metric]=d
    (HERE/'results.json').write_text(json.dumps(dict(selected={k:sel[k] for k in ['visual','fusion']},route=route,
         test=alltags,aggregate=agg),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    choose() if sys.argv[1]=='select' else summarize()
