from collections import defaultdict
from pathlib import Path
import json
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/'cfa-restoration'
sys.path.insert(0,str(TRAIN))
import select_and_report as stats

def harvest(mode):
    rows=json.loads((HERE/'design.json').read_text())['clips'];unit={}
    for q in rows:
        k=q['clip_id'];p=HERE/'images'/k/'complete.json'
        while not p.is_file():
            time.sleep(2)
        unit[k]=json.loads(p.read_text())['windows']
    by=defaultdict(list);counts={}
    kinds=['classical','small','ideal','bm','dense']
    if mode=='complete':
        kinds+=['five','five_fixed','ideal_five_causal','ideal_five_centered']
    for kind in kinds:
        count=0
        for i,(k,windows) in enumerate(unit.items()):
            if kind=='bm' and i>=15 or kind=='dense' and i%3:
                continue
            for start in windows:
                if kind=='five_fixed':
                    location=TRAIN/'five-inference/scores/fresh'/k/f'{start}.json'
                elif kind.startswith('ideal_five_'):
                    location=HERE.parent/'five-frame-benchmark/calibration/scores/fresh'/kind.split('_')[-1]/f'{k}_{start}.json'
                else:
                    location=HERE/'scores'/kind/k/f'{start}.json'
                while not location.is_file():
                    time.sleep(1)
                record=json.loads(location.read_text())
                if 'scores' in record:
                    for l,v in record['scores'].items():
                        tr=v['track'];arr=[*v['rgb']['db'],np.nan,np.nan,tr['standard']['all']['epe'],tr['standard']['all']['ret'],tr['gaussian']['all']['epe'],tr['gaussian']['all']['ret']]
                        by[l,kind,k].append(arr)
                else:
                    for l,arms in record['results'].items():
                        for m,v in arms.items():
                            tr=v['tracks'];arr=[*v['rgb']['db'],v['chroma_rmse'],v['first_frame_edge_rmse'],tr['standard']['all']['epe'],tr['standard']['all']['ret'],tr['gaussian']['all']['epe'],tr['gaussian']['all']['ret']]
                            by[l,m,k].append(arr)
                count+=1
        counts[kind]=count
    return {k:np.mean(v,axis=0) for k,v in by.items()},unit,counts
def main(mode):
    data,u,counts=harvest(mode);chosen=json.loads((TRAIN/'selection.json').read_text())['compact']
    out={};routes=[k for k,windows in u.items() if windows];dense=[k for k in routes if (int(k)-1)%3==0];short=[k for k in routes if int(k)<=15]
    for l in stats.LEVELS:
        methods=sorted({m for lev,m,k in data if lev==l});absolute={}
        def arr(m,keys):
            return np.stack([data[l,m,k] for k in keys])
        for m in methods:
            keys=[k for k in routes if (l,m,k) in data];a=arr(m,keys)
            absolute[m]=dict(routes=len(keys),means=a.mean(0).tolist())
        cf=[m for m in methods if m.startswith(('raw8_','raw12_'))]
        ids=[m for m in methods if m.startswith('ideal_') and 'five' not in m]
        checks=[
            ('selected_vs_frozen',chosen,['raw8_detail_planes'],routes),
            ('selected_vs_all_standard_classical',chosen,cf,routes),
            ('selected_vs_full_classical_in_bm',chosen,cf+['plane_bm_four','post_bm_four','plane_bm','post_bm'],short),
            ('selected_vs_spatial',chosen,['spatial'],routes),('selected_vs_old',chosen,['prior'],routes),
            ('selected_vs_plain',chosen,['plain'],routes),('ideal_sensor_vs_realistic_same_learned','ideal_prior',['prior'],routes),
            ('ideal_sensor_vs_realistic_same_recipe','ideal_detail',['raw12_detail'],routes),
            ('ideal_best_observed_vs_chosen','ideal_prior',[chosen],routes),
            ('precision_and_signed_black','raw12_detail',['raw8_detail_planes'],routes),
            ('dense_fourfold_vs_same_area','extra_detail',['equal_detail'],dense),
            ('dense_equal_vs_native_classic','equal_detail',['raw12_detail'],dense),
            ('dense_higher_light_vs_native_classic','extra_detail',['raw12_detail'],dense),
            ('dense_equal_vs_native_learned','equal_detail',[chosen],dense),
            ('dense_higher_light_vs_native_learned','extra_detail',[chosen],dense)]
        if mode=='complete':
            checks += [('selected_vs_corrected_five',chosen,['five_fixed'],routes),('corrected_five_vs_selected','five_fixed',[chosen],routes),
                ('five_corrected_vs_stock','five_fixed',['five'],routes),('ideal_causal_vs_our_ideal','ideal_five_causal',['ideal_prior'],routes),
                ('ideal_centered_vs_our_ideal','ideal_five_centered',['ideal_prior'],routes),('ideal_causal_vs_ideal_all_classic','ideal_five_causal',[a for a in ids if a!='ideal_prior'],routes)]
        comps={}
        for name,cand,refs,keys in checks:
            a=arr(cand,keys);b=[arr(m,keys) for m in refs]
            comp=stats.compare(a,b,np.random.default_rng(108630))
            delta=np.stack([(a-r)*stats.DIRECTION for r in b],1)
            best=np.argmin(delta.mean(0),axis=0)
            comp.update(routes=len(keys),comparator_per_metric=[refs[i] for i in best],wins=(delta[:,best[0],0]>0).sum().item(),candidate=cand)
            comps[name]=comp
        out[l]=dict(methods=absolute,comparisons=comps)
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        return None if isinstance(x,float) and not np.isfinite(x) else x
    p=HERE/('results.json' if mode=='complete' else 'optics-results.json')
    p.write_text(json.dumps(clean(dict(metrics=stats.COLS,counts=counts,windows=u,results=out)),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    main(sys.argv[1])
