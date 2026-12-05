"""Route-clustered estimates, nuisance controls reselected inside each bootstrap draw."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from common import HERE,BASE,SOURCE,read,write,specs
from common import module
local=module('stereo_pose_scoring',HERE/'score.py')
CLASSIC,LIGHTS,JOINT,RGB_OPT,dev_methods=local.CLASSIC,local.LIGHTS,local.JOINT,local.RGB_OPT,local.dev_methods

CAP=np.array([15.,250.,0.])
METRICS=('rotation_deg','translation_mm','success')
def vec(r):
    if r is None or not r['ok']:return CAP.copy()
    return np.array([min(CAP[0],r['orientation_deg']),min(CAP[1],r['translation_mm']),1.])

def load(phase,light,policy,names):
    grid={};caps={}
    for row in specs(phase):
        rid=row['clip_id'];directory=HERE/'records'/phase/rid
        complete=read(directory/'complete.json')
        by={s:read(directory/f'{s}-{light}.json')['methods'] for s in complete['windows']}
        grid[rid]={m:[by[s][m][policy] if s in by else None for s in (38,98)] for m in names}
        caps[rid]={m:np.mean([vec(r) for r in vv],axis=0) for m,vv in grid[rid].items()}
    return grid,{m:np.array([c[m] for c in caps.values()]) for m in names}

def select():
    result={};prior=read(BASE/'temporal-restoration/selection.json')
    for light in LIGHTS:
        names=sorted(dev_methods(light))
        controls=[k for k in names if k.split('-')[1] in CLASSIC]
        chosen={k for k in names if k.split('-')[1] not in CLASSIC};chosen.update(f'{ms}-single' for ms in (4,8,12,20))
        chosen.update('-'.join(prior[str(light)][k].split('-')[:2]) for k in ('joint','rgb'))
        winners={}
        for pol in ('own','fixed'):
            _,bank=load('dev',light,pol,names)
            for i,metric in enumerate(METRICS):
                sign=-1 if i==2 else 1
                ranked=sorted(controls,key=lambda m:(sign*bank[m][:,i].mean(),m))
                chosen.update(ranked[:2]);winners[pol+'_'+metric]=ranked[:2]
        chosen.update(f'{JOINT[light]}-{m}' for m in ('bm3d','bm3d_four','bm3d_four_detail'))
        result[str(light)]=dict(methods=sorted(chosen),strongest_dev=winners)
    dest=HERE/'selection.json'
    if dest.exists():assert result==read(dest)
    else:write(dest,result)

def intervals(x):
    return np.quantile(x,[.025,.975]).tolist()

def summarize(phase):
    settings=read(HERE/'selection.json');all_out={}
    for light in LIGHTS:
        selection=dev_methods(light) if phase=='dev' else settings[str(light)]['methods']
        names=sorted(set(selection)|{'sharp','hold'})
        controls=[m for m in names if '-' in m and m.split('-')[1] not in ('motion','video','rgb','task')]
        candidate=f'{JOINT[light]}-motion';bank={}
        for pol in ('own','fixed'):
            grid,arr=load(phase,light,pol,names)
            n=len(grid);rng=np.random.default_rng(916503)
            weight=rng.multinomial(n,np.ones(n)/n,size=20000)/n
            reference_records={rid:[t for t in grid[rid]['hold'] if t] for rid in grid}
            population=dict(assigned_routes=n,assigned_windows=n*2,
                recorded_windows=sum(len(v) for v in reference_records.values()),
                zero_window_routes=sum(len(v)==0 for v in reference_records.values()),
                one_window_routes=sum(len(v)==1 for v in reference_records.values()))
            absolute={};signed=arr[candidate]
            for m in names:
                rows=[v for r in grid.values() for v in r[m] if v is not None]
                ok=[v for v in rows if v['ok']]
                def fn(key):return float(np.mean([v[key] for v in ok])) if ok else None
                absolute[m]=dict(assigned_capped=arr[m].mean(0).tolist(),valid=len(ok),reasons=dict(Counter(v['reason'] for v in rows)),
                    conditional_uncapped=[fn('orientation_deg'),fn('translation_mm')],median_valid=[float(np.median([v[k] for v in ok])) if ok else None for k in ('orientation_deg','translation_mm')],
                    init_median=float(np.median([v['initial'] for v in rows])) if rows else None,
                    inliers_median=float(np.median([v['inliers'] for v in rows])) if rows else None)
            comparisons={}
            controls_exact=sorted(controls)
            for control in ['strongest_classical',f'{JOINT[light]}-video',f'{JOINT[light]}-rgb',f'{RGB_OPT[light][0]}-{RGB_OPT[light][1]}','sharp','hold',f'{JOINT[light]}-single']:
                allowed=controls_exact if control=='strongest_classical' else [control]
                entries={}
                for i,metric in enumerate(METRICS):
                    direction=-1 if i==2 else 1
                    delta=np.stack([direction*(arr[m][:,i]-signed[:,i]) for m in allowed],axis=1)
                    values=delta.mean(0);j=int(np.argmin(values));best=allowed[j]
                    matched_by_world=[]
                    paired_windows=0
                    if i<2:
                        key=('orientation_deg','translation_mm')[i]
                        for row in grid.values():
                            dd=[a[key]-b[key] for a,b in zip(row[best],row[candidate]) if a and b and a['ok'] and b['ok']]
                            if dd:matched_by_world.append(np.mean(dd));paired_windows+=len(dd)
                    bootstrap=(weight@delta).min(axis=1)
                    entries[metric]=dict(control=best,gain=float(values[j]),ci=intervals(bootstrap),
                        positive_routes=int((delta[:,j]>0).sum()),matched_valid_windows=paired_windows,matched_gain=float(np.mean(matched_by_world)) if matched_by_world else None)
                comparisons[control]=entries
            primary=comparisons['strongest_classical'];verdict=(primary['rotation_deg']['gain']>=.10 and primary['translation_mm']['gain']>=5.
                 and primary['rotation_deg']['ci'][0]>0 and primary['translation_mm']['ci'][0]>0 and primary['success']['ci'][0]>=-.05)
            bank[pol]=dict(population=population,absolute=absolute,comparisons=comparisons,useful_joint=bool(verdict))
        all_out[str(light)]=bank
    write(HERE/(phase+'-results.json'),all_out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','dev','test']);a=p.parse_args()
    if a.phase=='freeze':select()
    else:summarize(a.phase)
