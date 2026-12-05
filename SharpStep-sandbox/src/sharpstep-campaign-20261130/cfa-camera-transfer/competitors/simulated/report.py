from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import BASE,HERE,LEVELS,save_json
OUT=HERE/'simulated'; FRESH=BASE/'cfa-independent'

def row(v):
    t=v['tracks']
    return np.r_[v['rgb']['db'],v['rgb']['mse'],t['standard']['all']['epe'],t['standard']['all']['ret'],t['gaussian']['all']['epe'],t['gaussian']['all']['ret']]
def summarize():
    worlds=[v['clip_id'] for v in json.loads((FRESH/'design.json').read_text())['clips'][:15]]
    groups={}
    rng=np.random.default_rng(108630);idx=rng.integers(15,size=(12000,15))
    sign=np.array([1,1,-1,-1,-1,1,-1,1])
    for l,_ in LEVELS:
        by={}
        for k in worlds:
            items=[]
            for s in json.loads((FRESH/'images'/k/'complete.json').read_text())['windows']:
                new=OUT/'test'/k/f'{s}.json'
                while not new.is_file():time.sleep(2)
                layer={}
                for kind in ('classical','small','bm','additional'):
                    p=new if kind=='additional' else FRESH/'scores'/kind/k/f'{s}.json'
                    data=json.loads(p.read_text())['results'][str(l)]
                    layer.update({tag:row(r) for tag,r in data.items() if kind!='small' or tag=='cfa'})
                items.append(layer)
            by[k]={tag:np.mean([w[tag] for w in items],0) for tag in items[0]}
        names=sorted(by[worlds[0]]); matrices={tag:np.stack([by[k][tag] for k in worlds]) for tag in names}
        a=matrices['cfa']; comparators=[k for k in names if k!='cfa'];rivals=[matrices[k] for k in comparators]
        ds=np.stack([(a-r)*sign for r in rivals],1)
        winidx=np.argmin(ds.mean(0),0)
        contrast=ds.mean(0).min(0)
        boot=ds[idx].mean(1).min(1)
        ci=np.quantile(boot,[.025,.975],axis=0).T
        paired=ds[:,winidx[0],0]
        wins=int(sum(paired>0));interval=binomtest(wins,15).proportion_ci()
        groups[l]=dict(best_by_metric=[comparators[q] for q in winidx],mean=contrast.tolist(),ci=ci.tolist(),means={k:v.mean(0).tolist() for k,v in matrices.items()},
            full_db_deltas=dict(zip(worlds,paired.tolist())),range=[paired.min(),paired.max()],wins=wins,win_interval_method='Clopper-Pearson exact',
            win_ci=list(interval),pooled={k:10*np.log10(255**2/v[:,2].mean()) for k,v in matrices.items()})
    save_json(OUT/'results.json',dict(worlds=worlds,windows=30,metrics=['full_db','crop8_db','mse','crop8_mse','std_epe','std_ret','gaussian_epe','gaussian_ret'],groups=groups))

if __name__=='__main__':summarize()
