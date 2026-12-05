from pathlib import Path
import argparse
import json
import numpy as np

def avg(vals):
    return float(np.mean(vals)) if vals else None

def series(rows,select):
    metrics=('epe','retention','full','crop8','pooled_full','pooled_crop8')
    modes=tuple(rows[0]['windows'][0]['methods'])
    selected={r['clip']:[w for w in r['windows'] if select(w)] for r in rows}
    per={}
    for r in rows:
        ww=selected[r['clip']]
        per[r['clip']]={k:{m:avg([w['methods'][k][m] for w in ww if w['methods'][k][m] is not None]) for m in metrics} for k in modes}
    families={}
    for family in sorted({r['family'] for r in rows}):
        own=[r for r in rows if r['family']==family]
        fam={}
        for mode in modes:
            fam[mode]={}
            for m in metrics:
                vals=[per[r['clip']][mode][m] for r in own if per[r['clip']][mode][m] is not None]
                fam[mode][m]=avg(vals)
        families[family]=fam
    stats={k:{m:avg([f[k][m] for f in families.values() if f[k][m] is not None]) for m in metrics} for k in modes}
    pairs={}
    for a,b in [('sharp','photon8'),('P','photon8'),('S','photon8'),('P','S'),('photon2','photon8'),('photon10','photon8'),('photon20','photon8'),('photon8','raw8')]:
        out={}
        for metric in metrics:
            sign=-1 if metric=='epe' else 1
            rr={name:sign*(m[a][metric]-m[b][metric]) for name,m in per.items() if m[a][metric] is not None and m[b][metric] is not None}
            groups={f:avg([rr[r['clip']] for r in rows if r['family']==f and r['clip'] in rr]) for f in families}
            out[metric]=dict(families=groups,per_branch=rr,mean=avg([x for x in groups.values() if x is not None]),n=len(rr))
        pairs[a+' vs '+b]=out
    wid=[w for ww in selected.values() for w in ww]
    return dict(windows=len(wid),supported=sum(w['eligible']>0 for w in wid),high=sum(w['above_train'] for w in wid),
          high_supported=sum(w['eligible']>0 and w['above_train'] for w in wid),
          initial=sum(w['detected'] for w in wid),visible=sum(w['visible'] for w in wid),eligible=sum(w['eligible'] for w in wid),
          changed=sum(w['changed'] for w in wid),stats=stats,contrasts=pairs,families=families)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scores',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    rows=[json.loads(x.read_text()) for x in sorted(args.scores.glob('*.json'))]
    assert len(rows)==9
    primary={r['clip']:next(w for w in r['windows'] if w['first']==48) for r in rows}
    groups={k:series(rows,f) for k,f in [('primary',lambda w:w['first']==48),('primary_high',lambda w:w['first']==48 and w['above_train']),
               ('all108',lambda w:w['first']%12==0),('all_high',lambda w:w['first']%12==0 and w['above_train']),('tail',lambda w:w['first']==138)]}
    result=dict(groups=groups,primary=primary,source_changes_all={r['clip']:r['changed_ids'] for r in rows},
         all150_photo={k:{m:avg([r['photo_all'][k][m] for r in rows if r['photo_all'][k][m] is not None]) for m in ('full','crop8','pooled_full','pooled_crop8')} for k in rows[0]['photo_all']})
    args.output.write_text(json.dumps(result,indent=1,sort_keys=True,allow_nan=False)+'\n')
