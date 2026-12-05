"""Sensitivity of a near-zero percentile endpoint; read only complete 30-family paired observations."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
H=Path(__file__).resolve().parent
D=H/'confirmation'
def check(a):
    r=np.asarray(a);n=len(r);se=stats.sem(r)
    rng=np.random.default_rng(631204091)
    boot=np.concatenate([r[rng.integers(n,size=(10000,n))].mean(1) for _ in range(200)])
    seed_results=[]
    for seed in range(120,130):
        rg=np.random.default_rng(seed);mu=r[rg.integers(n,size=(20000,n))].mean(1)
        seed_results.append(float(np.quantile(mu,.025)))
    pos=sum(r>1e-9);neg=sum(r< -1e-9)
    signflip=np.concatenate([(rng.choice([-1,1],size=(10000,n))*r).mean(1) for _ in range(100)])
    return dict(n=n,mean=r.mean(),pair_t_95=stats.t.interval(.95,n-1,loc=r.mean(),scale=se),
                percentile_2M=np.percentile(boot,[2.5,97.5]).tolist(),lower_20k_ten_seeds=seed_results,
                nonzero_families=int(pos+neg),sign_test_two_sided=stats.binomtest(int(pos),int(pos+neg)).pvalue if pos+neg else 1.,
                signflip_symmetric_sensitivity=float(np.mean(abs(signflip)>=abs(r.mean())-1e-11)),
                leave_one_out_range=[float(np.min((r.sum()-r)/(n-1))),float(np.max((r.sum()-r)/(n-1)))])
def main():
    data=json.loads((D/'results.json').read_text());families=list(data['per_family'].values())
    gain=[v['sensor']['loss']-v['plan']['loss'] for v in families]
    original=json.loads((D/'audit/branch-results.json').read_text());readout={}
    for r in original:
        p=json.loads((D/'readout'/(r['key']+'.json')).read_text())
        x=[float(p[r['arm'][k]]['measured']['15']['accurate']) for k in ('plan','sensor')]
        readout.setdefault(r['family'],[]).append(100*(x[0]-x[1]))
    out=dict(primary=check(gain),secondary_patch_pp=check([np.mean(y) for y in readout.values()]))
    (D/'interval-sensitivity.json').write_text(json.dumps(out,indent=1)+'\n')
    for k,x in out.items():print(k,x['percentile_2M'],x['pair_t_95'],x['sign_test_two_sided'],x['signflip_symmetric_sensitivity'],x['lower_20k_ten_seeds'])
if __name__=='__main__':main()
