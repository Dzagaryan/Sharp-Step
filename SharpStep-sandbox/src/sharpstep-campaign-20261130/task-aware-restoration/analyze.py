"""Select only on the earlier 15 routes, then describe both development splits."""
from datetime import datetime,timezone
from pathlib import Path
import json
import sys
import hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
GAUSSES=['g0','g06','g10','g16','g24']
SIMPLE=GAUSSES[1:]+['m3','m5','bl']
CANDIDATES=['g0',*SIMPLE]+[f'{g}_{side}_{lo}' for g in ('g16','g24') for side in ('weak','rich') for lo in (2,8)]+['g16_half','g24_half']
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(split,addlocal=False):
    paths=sorted((HERE/split).glob('*.json'))
    assert len(paths)==30
    l=[read(p) for p in paths]
    if split=='train' and addlocal:
        for p,r in zip(paths,l):
            q=read(HERE/'local'/p.name);r['methods'].update(q['methods'])
    return l
def stats(v):
    x=np.array(v,dtype='f8')
    if not len(x):return None
    rng=np.random.default_rng(720061)
    vals=x[rng.integers(len(x),size=(20000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),ci95=np.quantile(vals,[.025,.975]).tolist(),positive=int((x>0).sum()),routes=len(x))
def values(rows,name,key='all'):
    buckets={}
    for r in rows:
        m=r['methods'][name];b=r['methods']['photon']
        if m[key] is None or b[key] is None:continue
        out={'epe':b[key]['epe']-m[key]['epe'],'held':m[key]['held']-b[key]['held']}
        if m['psnr'] is not None:out.update(psnr=m['psnr']-b['psnr'],crop8=m['crop8']-b['crop8'])
        buckets.setdefault(r['id'],[]).append(out)
    if not buckets:return {}
    metrics=next(iter(buckets.values()))[0]
    return {k:stats([np.mean([z[k] for z in l]) for l in buckets.values()]) for k in metrics}
def measure_local():
    ids=range(1,16);fit={}
    for band in range(3):
        scores={}
        for name in GAUSSES:
            group=[]
            for k in ids:
                windows=[]
                for f in (38,98):
                    with np.load(HERE/'train'/f'{k:04}-{f}.npz') as z:
                        mask=np.digitize(z['feature_sd'],[4.,12.])==band
                        if mask.any():windows.append(float(z[name+'_all_e'][mask].mean()))
                if windows:group.append(np.mean(windows))
            scores[name]=float(np.mean(group)) if group else 2.
        fit[str(band)]=scores
    tags=[min(GAUSSES,key=lambda k:fit[str(band)][k]) for band in range(3)]
    write(HERE/'train-local.json',dict(labels=tags,scores=fit))
def passes(v):
    return v['psnr']['mean']>=-.10 and v['crop8']['mean']>=-.10 and v['held']['mean']>=-3
def freeze():
    rows=load('train',True)
    candidates=CANDIDATES+['local']
    v={k:values(rows,k) for k in candidates}
    eligible=[k for k in candidates if passes(v[k])]
    if not eligible:eligible=['photon'];v['photon']=values(rows,'photon')
    best=eligible[0]
    for k in eligible[1:]:
        if v[k]['epe']['mean']>v[best]['epe']['mean']+1e-8:best=k
    write(HERE/'FROZEN.json',dict(registered=datetime.now(timezone.utc).isoformat(),candidate=best,
        local=read(HERE/'train-local.json')['labels'],eligible=eligible,training=v,
        protocol_sha256=hashfile(HERE/'PROTOCOL.md'),code_sha256=hashfile(HERE/'experiment.py'),
        selection_sha256=hashfile(Path(__file__))))
def report(split):
    rows=load(split,True);frozen=read(HERE/'FROZEN.json');best=frozen['candidate']
    tags=list(rows[0]['methods'])
    score={k:values(rows,k) for k in tags}
    near={k:{s:values(rows,k,s) for s in ('near1','near1_sharp')} for k in ('photon','sharp','candidate','g0',best)}
    fits={}
    for constrained in (True,False):
        wins={}
        for r in rows:
            choices=[]
            for k in ['photon',*CANDIDATES,'local']:
                m=r['methods'][k];b=r['methods']['photon']
                if constrained and (m['psnr']-b['psnr']<-.10 or m['crop8']-b['crop8']<-.10 or m['all']['held']-b['all']['held']< -3.):continue
                choices.append((m['all']['epe'],k))
            _,k=min(choices)
            m=r['methods'][k];b=r['methods']['photon']
            wins.setdefault(r['id'],[]).append(dict(name=k,epe=b['all']['epe']-m['all']['epe'],
                held=m['all']['held']-b['all']['held'],psnr=m['psnr']-b['psnr'],crop8=m['crop8']-b['crop8']))
        fits['window_constrained' if constrained else 'window_unconstrained']={key:stats([np.mean([w[key] for w in win]) for win in wins.values()]) for key in ['epe','held','psnr','crop8']}
    bounds={}
    for r in rows:
        with np.load(HERE/split/f"{r['id']}-{r['start']}.npz") as z:
            table=np.stack([z[k+'_all_e'] for k in GAUSSES]);improve=table[0]-table.min(0)
            bounds.setdefault(r['id'],[]).append(float(improve.mean()))
    fits['point_unconstrained']=stats([np.mean(v) for v in bounds.values()])
    chosen=score[best]
    gate=passes(chosen) and chosen['epe']['mean']>=.02
    potential=gate or (fits['window_constrained']['epe']['mean']>=.02 and chosen['epe']['mean']>0)
    write(HERE/(split+'-results.json'),dict(split=split,candidate=best,primary=chosen,by_method=score,near=near,
        upper_bounds=fits,meets_point_goal=gate,development_signal=potential,
        oracle_scope='per-window or per-point selection with complete future geometry; no deployable policy'))
    print(split,best,{k:round(v['mean'],5) for k,v in chosen.items()},'oracle',fits['window_constrained']['epe'],flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='fit':measure_local()
    elif stage=='freeze':freeze()
    else:report(stage)
