"""Equal-rollout estimates, common-support contrasts and exposure-only range strata."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'north-star-original-motion-range-v1'
BASE=['raw','Fast0','FastG','FastS','FastC'];NEURAL=['RGB3','NetS','NetC']
OPTICAL=['epe','retention'];PHOTO=['full','crop']
def load(p):return json.loads(p.read_text())
def avg(x):
    a=[y for y in x if y is not None]
    return float(np.mean(a)) if a else None

def estimate(x):
    xs=[y for y in x if y is not None]
    if not xs:return dict(n=0,mean=None,ci95=None)
    m=float(np.mean(xs));n=len(xs)
    h=float(t.ppf(.975,n-1)*np.std(xs,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,ci95=[m-h,m+h] if h is not None else None)

def threshold():
    data=[load(OLD/'scores'/f'corpus-{n:02d}.json') for n in range(1,41)]
    assert all(s['split']=='train' for s in data)
    a=[w['ray'] for z in data for w in z['data']['20']['windows']]
    assert len(a)==480
    v=float(np.quantile(a,.75))
    assert v==1.9910740651307515==load(OLD/'results.json')['train_q75_px192']
    return v

def join(root,mode):
    group={}
    for p in sorted((root/'fast').glob('*.json')):
        z=load(p);key=p.stem
        if mode=='full':
            v=load(root/'net'/p.name)
            assert z['clip']==v['clip'] and z['history_valid']==v['history_valid']
            for w,s in zip(z['windows'],v['windows'],strict=True):
                assert all(w[k]==s[k] for k in ('first','ray','high','detected','geometric','support'))
                assert w['scores']['raw']==s['scores']['raw'] and w['scores']['sharp']==s['scores']['sharp']
                w['scores'].update(s['scores'])
            z['photos'].update(v['photos'])
        group[key]=z
    assert len(group)==20 and sorted(group)==[str(n) for n in range(41,61)]
    return group

def strata(z,d):
    ws=[w for w in z['windows'] if d=='all' or w['high']==(d=='high')]
    ff=list(range(150)) if d=='all' else [i for w in ws for i in range(w['first'],w['first']+12)]
    return ws,ff

def per_state(z,d,methods):
    ws,ff=strata(z,d)
    sup=[w for w in ws if w['support']]
    cov=dict(windows=len(ws),supported=len(sup),points=sum(w['support'] for w in sup),frames=len(ff))
    abs={}
    for a in methods+['sharp']:
        m={k:avg([w['scores'][a][k] for w in sup]) for k in OPTICAL}
        if a!='sharp':
            m.update({k:avg([z['photos'][a][i][k] for i in ff]) for k in PHOTO})
        abs[a]=m
    return dict(coverage=cov,absolute=abs)

def clipcontrast(z,s,d,a,b):
    def gain(key):
        if key in OPTICAL:
            am=s['absolute'][a][key];bm=s['absolute'][b][key]
            return None if am is None or bm is None else ((bm-am) if key=='epe' else (am-bm))
        f=strata(z,d)[1];xa=z['photos'][a];xb=z['photos'][b]
        return avg([xa[i][key]-xb[i][key] for i in f if xa[i][key] is not None and xb[i][key] is not None])
    return {k:gain(k) for k in OPTICAL+([] if 'sharp' in (a,b) else PHOTO)}

def summarize(records,methods):
    nominal=['raw','Fast0','FastG','FastS']+(['RGB3','NetS'] if 'NetS' in methods else [])
    rgb=['raw','Fast0']+(['RGB3'] if 'RGB3' in methods else [])
    result={}
    for split in ('test','validation'):
        cases={k:z for k,z in records.items() if z['split']==split}
        assert len(cases)==10
        rows={};contr={}
        for d in ('all','high','low'):
            states={k:per_state(z,d,methods) for k,z in cases.items()}
            cov={k:sum(s['coverage'][k] for s in states.values()) for k in ('windows','supported','points','frames')}
            cov['tracking_states']=sum(s['coverage']['supported']>0 for s in states.values());cov['assigned_states']=sum(s['coverage']['windows']>0 for s in states.values())
            abs={a:{q:estimate([s['absolute'][a][q] for s in states.values()]) for q in OPTICAL+([] if a=='sharp' else PHOTO)} for a in methods+['sharp']}
            rank=lambda a:(abs[a]['epe']['mean'],-abs[a]['retention']['mean'],-abs[a]['full']['mean'],-abs[a]['crop']['mean'],a)
            best=min(nominal,key=rank);best_rgb=min(rgb,key=rank)
            pairs=[(a,b) for a in methods for b in methods if a!=b]+[('sharp','raw')];effects={};cd={}
            for a,b in pairs:
                p=a+' vs '+b
                vv={k:clipcontrast(z,states[k],d,a,b) for k,z in cases.items()}
                cd[p]=vv;effects[p]={q:estimate([x[q] for x in vv.values()]) for q in next(iter(vv.values()))}
            exact={a:{q:sum(sum(z['photos'][a][i][q] is None for i in strata(z,d)[1]) for z in cases.values()) for q in PHOTO} for a in methods}
            rows[d]=dict(coverage=cov,strongest=best,strongest_rgb=best_rgb,absolute=abs,contrasts=effects,states=states,exact_frames=exact)
            contr[d]=cd
        inter={}
        for p,bh in contr['high'].items():
            bl=contr['low'][p]
            inter[p]={k:estimate([h[k]-bl[name][k] for name,h in bh.items() if h[k] is not None and bl[name][k] is not None]) for k in next(iter(bh.values()))}
        rows['high_minus_low_interaction']=inter
        result[split]=rows
    return result

def export(records,results,root):
    with (root/'per-window.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['clip','split','seed','first','high','range_px192','near_detected','near_visible','near_sharp_supported','method','epe','retention'])
        for k,z in records.items():
            for w in z['windows']:
                for a,s in w['scores'].items():writer.writerow([k,z['split'],z['seed'],w['first'],w['high'],w['ray'],w['detected'],w['geometric'],w['support'],a,s['epe'],s['retention']])
    with (root/'per-frame.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['clip','split','seed','frame','center_s','physical_close_cutoff_s','history_valid','method','sha256','PSNR_full_finite','PSNR_crop8_finite'])
        for k,z in records.items():
            for a,frames in z['photos'].items():
                for i,g in enumerate(frames):writer.writerow([k,z['split'],z['seed'],i,z['centers_s'][i],z['cutoff_s'][i],z['history_valid'][i],a,g['sha'],g['full'],g['crop']])

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['fast','full'],required=True);p.add_argument('--root',type=Path,default=HERE);a=p.parse_args()
    methods=BASE+(NEURAL if a.mode=='full' else [])
    cases=join(a.root/'scores',a.mode);v=threshold()
    results=summarize(cases,methods)
    original=load(OLD/'results.json')['domains']
    for s,rows in results.items():
        for d in ('all','high','low'):
            old=original[s+'/20']['stats'][d];new=rows[d]
            assert new['coverage']['windows']==old['assigned'] and new['coverage']['supported']==old['eligible'] and new['coverage']['points']==old['points']
            for m in OPTICAL:
                o=old[m]
                previous=o.get('mean',o.get('estimate'))
                assert abs(new['contrasts']['sharp vs raw'][m]['mean']-previous)<1e-10
    out=a.root/('results.json' if a.mode=='full' else 'fast-preview.json')
    out.write_text(json.dumps(dict(mode=a.mode,threshold=v,results=results),indent=1,allow_nan=False)+'\n')
    if a.mode=='full':export(cases,results,a.root)
if __name__=='__main__':main()
