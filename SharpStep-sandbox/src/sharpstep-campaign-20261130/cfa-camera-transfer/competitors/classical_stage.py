"""Publish the finished classical-only leg after both neural checkpoints have been frozen."""
import json
import numpy as np
from paths import HERE,PARENT,DESIGN,LEVELS,MISSIONS,module,save_json

def main():
    assert all((HERE/'weights'/f/'frozen.json').exists() for f in ('train','holdout'))
    rep=module('matched_reference_report',PARENT/'report.py')
    first={};draw=np.zeros((12000,8));rng=np.random.default_rng(882013)
    for f in DESIGN['folds'].values():
        ix=[MISSIONS.index(m) for m in sorted(f)];draw[:,ix]=rng.multinomial(4,[.25]*4,12000)/8
    for m in MISSIONS:
        rows=[]
        for start in DESIGN['test']:
            a=json.loads((PARENT/'scores'/m/f'{start}.json').read_text())
            b=json.loads((HERE/'scores/bm'/m/f'{start}.json').read_text())
            assert (b['mission'],b['trained'],b['start'])==(m,a['trained'],start)
            for l,g in b['results'].items():a['results'][l].update(g)
            rows.append(a)
        first[m]=rows
    out={}
    for l,_ in LEVELS:
        l=str(l);tags=['camera','camera_bm_direct','camera_bm_four']
        arr={k:np.stack([rep.mission_summary(first[m],l,k) for m in MISSIONS]) for k in tags}
        gain=rep.compare(arr['camera'],[arr[k] for k in tags[1:]],draw)
        out[l]=dict(means={k:v.mean(0).tolist() for k,v in arr.items()},compact_vs_best_bm=gain)
    save_json(HERE/'classical-stage.json',dict(missions=8,windows=88,groups=out))
if __name__=='__main__':main()
