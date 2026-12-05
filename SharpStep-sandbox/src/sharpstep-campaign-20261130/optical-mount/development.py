from mount import *
from optics import *
import csv
CONFIGS={'main':PLANT,'slow':dict(PLANT,hz=4.,delay=25)}
GAINS=(0.,.25,.5,1.)
def cases(src):
    specs=read(src/'design.json')['clips']
    for spec in specs:yield spec,[o for o in specs if o['family']==spec['family']]
def savecsv(path,rows):
    with open(path,'w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score_mode(case,g,cfg,base,ff=None,gain=0,receipt='correct',depth=1):
    a,st=case.run(base,ff,gain,receipt,cfg)
    v=optics(g,case,a,cfg,depth)
    return {k:float(np.mean(z)) for k,z in v.items()}
def collect(lane,n):
    for k,(sp,sibs) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        dst=HERE/'dev'/f"{sp['clip_id']}.json"
        if dst.exists():continue
        c=Case(DEV,sp,sibs);g=scores(c);vals=[]
        for profile,cfg in CONFIGS.items():
            for base in BASES:
                for ff,weight in [(None,0.)]+[(name,value) for name in ('learned','plain','now') for value in GAINS[1:]]:
                    o=score_mode(c,g,cfg,base,ff,weight)
                    vals.append(dict(profile=profile,base=base,ff=ff or 'none',gain=weight,**o))
            for name,ideal in [('fixed',False),('ideal',True)]:
                o=optics(g,c,None,cfg,ideal=ideal)
                vals.append(dict(profile=profile,base=name,ff='none',gain=0.,**{k:float(np.mean(z)) for k,z in o.items()}))
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],v=vals))
def finish():
    from collections import defaultdict
    files=list((HERE/'dev').glob('*.json'));assert len(files)==27
    groups=defaultdict(list)
    for p in files:
        r=read(p)
        for v in r['v']:
            groups[v['profile'],v['base'],v['ff'],v['gain']].append(v)
    rows=[]
    for (profile,base,ff,gain),vv in groups.items():
        rows.append(dict(profile=profile,base=base,ff=ff,gain=gain,**{k:float(np.mean([v[k] for v in vv])) for k in ('rms','mtf','mtf2','crop','inner')}))
    savecsv(HERE/'development.csv',rows)
    chosen={}
    for profile in CONFIGS:
        avail=[r for r in rows if r['profile']==profile and r['base'] in BASES]
        best=min([r for r in avail if r['ff']=='none'],key=lambda r:r['rms'])
        line={};passed=[]
        for ff in ('learned','plain','now'):
            cand=min([r for r in avail if r['base']==best['base'] and r['ff'] in ('none',ff)],key=lambda r:r['rms'])
            line[ff]=cand
            if ff!='now' and best['rms']-cand['rms']>=.01 and cand['crop']>=best['crop']-.02:passed.append(cand)
        winner=min(passed,key=lambda r:r['rms']) if passed else None
        chosen[profile]=dict(baseline=best,alternatives=line,winner=winner)
    primary=next((k for k in ('main','slow') if chosen[k]['winner'] is not None),None)
    write(HERE/'gate.json',dict(primary=primary,profiles=chosen))
    print(json.dumps(chosen,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:collect(int(sys.argv[1]),int(sys.argv[2]))
    else:finish()
