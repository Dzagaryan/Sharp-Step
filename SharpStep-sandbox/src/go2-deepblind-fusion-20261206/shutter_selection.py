"""Audit model selection across two development distributions, on exact route/frame intersections."""
from collections import Counter
import csv
import numpy as np

from choice_cache import ROOT as BANK, SEED
from convergence_validation import compare, PAIRS
from data import read
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'shutter-selection'
CATALOG=('conditioned-candidates','coefficient-teacher','detail-mixture','edge-groups','edge-profile',
         'nested-edge','latent-exposure','photometric-integral','integrated-radiometry','signed-confidence',
         'context-selection','luminance-gain','single-rounding','gate-calibration','gate-initialization',
         'frame-adaptation','local-shutter','shutter-likelihood','calibrated-exposure','round4')
ANCHOR='RGB-основа DeepBlind'


def register():
    path=ROOT/'roster.json'
    if path.exists():
        return read(path)
    included={}
    missing=[]
    for group in CATALOG:
        root=HERE/group
        scores=root/'development'/str(SEED) if group=='round4' else root/'scores'
        names={p.name.split('-')[0] for p in (root/'fits').glob('*-'+str(SEED))}
        for name in sorted(names):
            arms={}
            for arm in ARMS:
                fit=root/'fits'/f'{name}-{arm}-{SEED}'
                files=(fit/'validation.csv',scores/name/(arm+'.csv'),fit/'best.pt',fit/'done.json')
                if all(f.is_file() for f in files):
                    arms[arm]=[str(f.relative_to(HERE)) for f in files]
            if len(arms)==len(ARMS):
                included[group+'/'+name]=arms
            else:
                missing.append(dict(method=group+'/'+name,missing=[a for a in ARMS if a not in arms]))
    base={s:str((BANK/'cache'/s/'frames.csv').relative_to(HERE)) for s in ('historical','validation')}
    sources={str(f.relative_to(HERE)):digest(f) for f in (HERE/'shutter_selection.py',ROOT/'protocol.txt')}
    lock=dict(methods=included,unfinished=missing,source=sources,anchor=base,seed=SEED)
    save_json(path,lock)
    return lock


def frame_values(path):
    data={}
    for r in rows(HERE/path):
        if r.get('condition','native')!='native':
            continue
        key=(r['family'],r['route'],r['frame'])
        if key in data:
            raise ValueError(('Repeated frame',path,key))
        data[key]=float(r['mse'])
    return data


def main():
    lock=register()
    if any(digest(HERE/k)!=v for k,v in lock['source'].items()):
        raise ValueError('Selection analysis changed after registration')
    srcs={}
    hist={}; dev={}
    for tag in ('historical','validation'):
        f=lock['anchor'][tag]
        target=hist if tag=='historical' else dev
        target[ANCHOR,'rgb']=frame_values(f)
        srcs[f]=digest(HERE/f)
    family_frames=[set(hist[ANCHOR,'rgb']),set(dev[ANCHOR,'rgb'])]
    if [len(k) for k in family_frames]!=[87,1155] or {k[0] for k in family_frames[0]} & {k[0] for k in family_frames[1]}:
        raise ValueError('Unexpected validation populations')
    for name,arms in lock['methods'].items():
        for arm,files in arms.items():
            for j,case in enumerate((hist,dev)):
                case[name,arm]=frame_values(files[j])
                if set(case[name,arm])!=family_frames[j]:
                    raise ValueError(('Unmatched validation set',name,arm,j))
            for f in files:
                srcs[f]=digest(HERE/f)
    hashes=ROOT/'source-hashes.json'
    if hashes.exists() and read(hashes)!=srcs:
        raise ValueError('Validation scores or weights have changed')
    if not hashes.exists():
        save_json(hashes,srcs)
    def mean(scores,families=None):
        fs=sorted(families or {k[0] for k in scores})
        return np.mean([np.mean([v for k,v in scores.items() if k[0]==f]) for f in fs])
    def best(data,arm,families=None):
        return min((n for n,a in data if a==arm),key=lambda n:(mean(data[n,arm],families),n))
    chosen={arm:best(hist,arm) for arm in ('rgb','full')}
    cases=[]
    def effect(label,n0,a0,n1,a1):
        cases.append(dict(comparison=label,base_model=n0,base_arm=a0,new_model=n1,new_arm=a1,
                          **compare(dev[n0,a0],dev[n1,a1])))
    effect('full_vs_selected_rgb',chosen['rgb'],'rgb',chosen['full'],'full')
    for a,b in PAIRS:
        effect('matched',chosen['full'],a,chosen['full'],b)
    keys=sorted(family_frames[1])
    families=sorted({k[0] for k in keys})
    if len(families)!=6:
        raise ValueError('Six validation families required')
    model_names=sorted(lock['methods'])
    by_frame=[]
    pooled={}; pooled_rgb={}
    for key in keys:
        best_here=min(model_names,key=lambda n:dev[n,'full'][key])
        pooled[key]=dev[best_here,'full'][key]
        pooled_rgb[key]=dev[chosen['rgb'],'rgb'][key]
        by_frame.append(dict(family=key[0],route=key[1],frame=key[2],diagnostic_full=best_here,
                             diagnostic_mse=pooled[key],selected_rgb=pooled_rgb[key]))
    cases.append(dict(comparison='reference_selects_full_per_frame',base_model=chosen['rgb'],base_arm='rgb',
                      new_model='reference choice per frame',new_arm='full',**compare(pooled_rgb,pooled)))
    folds=[]
    oof={'rgb':{},'full':{},'matched_rgb':{}}
    for fam in families:
        remaining=[f for f in families if f!=fam]
        picks={a:best(dev,a,remaining) for a in ('full','rgb')}
        held=[k for k in keys if k[0]==fam]
        for tag,(n,a) in dict(rgb=(picks['rgb'],'rgb'),full=(picks['full'],'full'),
                               matched_rgb=(picks['full'],'rgb')).items():
            oof[tag].update({k:dev[n,a][k] for k in held})
        m0,m1=[np.mean([oof[a][k] for k in held]) for a in ('rgb','full')]
        folds.append(dict(family=fam,frames=len(held),rgb=picks['rgb'],full=picks['full'],
                          mse_base=m0,mse_new=m1,gain=100*(1-m1/m0)))
    write_rows(ROOT/'held-family.csv',folds)
    write_rows(ROOT/'diagnostic-frames.csv',by_frame)
    write_rows(ROOT/'transferred-comparisons.csv',cases)
    ratios={a:100*(1-mean(oof['full'])/mean(oof[a])) for a in ('rgb','matched_rgb')}
    counts=Counter(r['diagnostic_full'] for r in by_frame)
    save_json(ROOT/'result.json',dict(models=len(model_names),matched_arms=len(ARMS),historical_selection=chosen,
              held_family_gain=ratios,held_family_models={a:dict(Counter(r[a] for r in folds)) for a in ('rgb','full')},
              oracle_counts=dict(counts),parameter_seed=SEED,source=digest(hashes)))
    print('Models:',len(model_names),'Historical winners:',chosen,'Leave-one-family-out gains:',ratios)


if __name__=='__main__':
    main()

