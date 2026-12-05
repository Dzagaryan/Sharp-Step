"""Select solely on 40 archived TRAIN routes and report only after the complete old VAL."""
from datetime import datetime,timezone
import hashlib,sys,json
import numpy as np
from policy import HERE,RULES
from analyze import values,passes,stats
from upper import solve
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def collect(split):
    rows=[read(p) for p in sorted((HERE/'routes').glob('*.json'))]
    rows=[r for r in rows if r['split']==split]
    assert len(rows)==(80 if split=='train' else 20)
    return rows
def freeze():
    rows=collect('train')
    methods=['g0',*sorted(RULES)];v={m:values(rows,m) for m in methods}
    qual=[m for m in methods if passes(v[m])]
    if not qual:
        qual=['photon'];v['photon']=values(rows,'photon')
    best=qual[0]
    for m in qual[1:]:
        if v[m]['epe']['mean']>v[best]['epe']['mean']+1e-8:best=m
    write(HERE/'FROZEN.json',dict(utc=datetime.now(timezone.utc).isoformat(),candidate=best,training=v,qualified=qual,
            patch_model_sha256=digest(HERE/'patch-calibration.json'),source_sha256={s:digest(HERE/s) for s in ('acquire.py','policy.py','measure.py','choose_model.py','PROTOCOL.md')}))
def report(split):
    rows=collect(split);frozen=read(HERE/'FROZEN.json')['candidate']
    names=list(rows[0]['methods'])
    effects={m:values(rows,m) for m in names}
    near={m:{s:values(rows,m,s) for s in ('near1','near1_sharp')} for m in ('sharp','candidate','g0',frozen)}
    selected=effects[frozen]
    qualified=passes(selected) and selected['epe']['mean']>=.02 and selected['epe']['ci95'][0]>0
    maximum=solve(rows,[m for m in names if m!='sharp'],'all')
    numbers=[r['methods']['photon']['all']['n'] for r in rows]
    write(HERE/f'{split}-results.json',dict(primary=selected,eligible_next=qualified,candidate=frozen,candidates=effects,near=near,
        windows=len(rows),landmarks=sum(numbers),route_count=len(set(r['id'] for r in rows)),upper_ceiling=maximum))
    print(split,frozen,selected,maximum['epe'],maximum['lp_upper_epe'],qualified,flush=True)
if __name__=='__main__':
    command=sys.argv[1]
    if command=='freeze':freeze()
    else:report(command)
