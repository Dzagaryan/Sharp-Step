"""Recompute optical and delivered contrasts from exact per-frame proposals, signed receipts and GT."""
import json
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from paths import read,write
from metrics import evaluate,ratios

def digest_scores(rows,gt_dir,live):
    summary={}
    for mode in sorted({r['mode'] for r in rows}):
        rr=[r for r in rows if r['mode']==mode]
        counter=np.zeros(18);errors={};hits=set();names=set();proposal=0;slots=0;est_new=0
        for r in rr:
            gt=read(gt_dir/r['clip']/'truth.json')
            preds=[e['detections'] if (not live or e['timely']) else [] for e in r['events']]
            count,_,frames=evaluate(gt,preds);counter+=count
            for j,(labels,ev,reads,counts) in enumerate(zip(gt,r['events'],preds,frames)):
                if ev.get('proposal') is not None:
                    proposal+=ev['proposal']['count'];slots+=1
                for item in reads:
                    ident=item['id'];key=(r['clip'],j,ident)
                    if ident not in counts['correct']:continue
                    target=next((a for a in labels if a['id']==ident and a['eligible']),None)
                    if target is None:continue
                    err=np.linalg.norm(np.array(item['corners'])-target['corner'],axis=1).mean()
                    errors[key]=float(err)
                    if err<=2:
                        hits.add(key);names.add((r['clip'],ident))
                        est_new+=item['source']=='split_refined'
        summary[mode]={'counts':counter.tolist(),'ratios':ratios(counter),'accepted_refined':est_new,
              'eligible_ever_objects':len(names),'proposals':proposal if slots else None,'errors':errors,'hits':hits}
    a=summary['split_classic'];b=summary['split_cfa']
    common=sorted(set(a['errors'])&set(b['errors']))
    diff=[a['errors'][k]-b['errors'][k] for k in common]
    vals={'n_common_ids':len(common),'mean_corner_gain_px':float(np.mean(diff)) if diff else None,
          'median_corner_gain_px':float(np.median(diff)) if diff else None,
          'useful_classic_only':[list(p) for p in sorted(a['hits']-b['hits'])],
          'useful_cfa_only':[list(p) for p in sorted(b['hits']-a['hits'])]}
    for r in summary.values():
        del r['hits'],r['errors']
    return dict(methods=summary,paired=vals)

def run(phase):
    stage=phase+'-split';root=HERE/'receipts'/stage
    sf=read(HERE/(stage+'-live.json'))['session'];rows=read(root/(sf+'-events.json'))['runs']
    out={}; gt=HERE/'captures'/phase
    for level in ('50','200','1000'):
        sel=[r for r in rows if str(r['light'])==level]
        counts={m:sorted([(r['clip'],j,e['proposal']) for r in sel if r['mode']==m for j,e in enumerate(r['events'])])
                    for m in ['split_classic','split_cfa']}
        assert counts['split_classic']==counts['split_cfa']
        out[level]={'all':digest_scores(sel,gt,False),'live':digest_scores(sel,gt,True),
                    'same_proposal_slots':len(counts['split_cfa'])}
    write(HERE/(stage+'-paired.json'),out)
    if phase=='dev':
        aux={}
        for l in ('50','200','1000'):
            records=[read(p)['rows'][l] for p in sorted((HERE/'scores/dev').glob('*.json'))]
            contrasts={}
            for name in ['prehead','detail']:
                x=np.array([r['cfa']['mse'] for r in records]);y=np.array([r[name]['mse'] for r in records])
                db=10*np.log10(y/x)
                contrasts[name]=dict(median_frame_gain=float(np.median(db)),mean_frame_gain=float(db.mean()),
                                  pooled_gain=float(10*np.log10(y.mean()/x.mean())))
            aux[l]=contrasts
        write(HERE/'development-psnr.json',aux)
if __name__=='__main__':run(sys.argv[1])
