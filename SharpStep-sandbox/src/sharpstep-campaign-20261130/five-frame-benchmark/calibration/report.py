from pathlib import Path
import json
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
def compare(a,refs):
    d=np.stack([a-r for r in refs],axis=1);w=np.random.default_rng(81462).multinomial(len(a),[1/len(a)]*len(a),10000)/len(a)
    draws=(w@d).min(1)
    return dict(mean=float(d.mean(0).min()),ci=np.quantile(draws,[.025,.975]).tolist(),positive_routes_vs_best=int((d[:,d.mean(0).argmin()]>0).sum()))
def main(domain):
    totals=dict(fresh=60,native=120,objects=34,robot=32)
    folder=HERE/'scores'/domain
    for mode in ('causal','centered'):
        while len(list((folder/mode).glob('*.json')))!=totals[domain]:time.sleep(2)
    records={mode:{p.stem:json.loads(p.read_text()) for p in (folder/mode).glob('*.json')} for mode in ('causal','centered')}
    keys=sorted(records['causal']);assert set(keys)==set(records['centered'])
    routes=sorted({v['source'] for v in records['causal'].values()});res={}
    for l,ms in [(50,20),(200,12),(1000,8)]:
        def collect(get):
            return np.array([np.mean([get(k) for k in keys if records['causal'][k]['source']==r]) for r in routes])
        by={m:collect(lambda k:records[m][k]['scores'][str(l)]['rgb']['db'][0]) for m in records}
        refs={};original={}
        if domain=='fresh':
            for m,kind in [('ideal_prior','small'),('ideal_four','ideal'),('ideal_detail','ideal'),('ideal_photon','ideal')]:
                def read(k):
                    r,st=k.split('_')
                    return json.loads((BASE/'cfa-independent/scores'/kind/r/(st+'.json')).read_text())['results'][str(l)][m]['rgb']['db'][0]
                refs[m]=collect(read)
        else:
            assert len(keys)==totals[domain]
            old={k:json.loads((HERE.parent/'scores'/domain/(k+'.json')).read_text()) for k in keys}
            for m in ('causal','centered'):
                original[m]=collect(lambda k:old[k]['methods'][str(l)][m]['rgb']['db'][0])
            if domain=='native':
                for m in ('original','mixed'):
                    refs[m]=collect(lambda k:old[k]['methods'][str(l)][m]['rgb']['db'][0])
                sys.path.insert(0,str(BASE/'temporal-network'))
                from select_models import table
                rr,c=table(BASE/'fast-confirm/development/confirmation',l)
                assert rr==routes
                refs.update({k:v[:,0] for k,v in c.items()})
                rr,c=table(BASE/'fast-confirm/evaluation',l);assert rr==routes
                refs['compact']=c[f'{ms}-video-standard'][:,0]
            else:
                foreign={k:json.loads((BASE/'adaptive-restoration/scores'/domain/(k+'.json')).read_text()) for k in keys}
                for m in ('classic','bm','bm4','old','mixed','adaptive'):
                    refs[m]=collect(lambda k:foreign[k]['levels'][str(l)]['methods'][m]['rgb']['db'][0])
        vals={}
        for m,v in by.items():
            vals[m]=dict(mean=float(v.mean()),relative_to_best=compare(v,refs.values()),
                relative_to_other=compare(v,[by['centered' if m=='causal' else 'causal']]),by_reference={k:compare(v,[a]) for k,a in refs.items()})
            if m in original:vals[m]['same_weights_vs_full']=compare(v,[original[m]])
        res[l]=dict(models=vals,reference_means={k:float(v.mean()) for k,v in refs.items()})
    out=dict(domain=domain,windows=len(keys),routes=len(routes),ids=routes,results=res)
    (HERE/f'results-{domain}.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main(sys.argv[1])
