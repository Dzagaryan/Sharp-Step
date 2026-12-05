"""One independent world per sample; choose on 20 only, evaluate on separate 10."""
from pathlib import Path
import json,sys,numpy as np
D=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def rows(stage):
    ids=range(1,21) if stage=='dev' else range(21,31)
    return [[read(D/stage/f'{i:04d}'/f'{j}.json') for j in (38,98)] for i in ids]
def boot(v):
    v=np.asarray(v);sel=np.random.default_rng(411031).integers(0,len(v),(24000,len(v)))
    return [float(v.mean()),*np.quantile(v[sel].mean(1),[.025,.975]).tolist(),int(np.sum(v>0))]
def overall(rr):
    return {k:{f:float(np.mean([w['result'][k][f] for world in rr for w in world])) for f in ('db','epe','ret')} for k in rr[0][0]['result']}
def choose():
    rr=rows('dev');tbl=overall(rr)
    previous=['dis','rgb-past','raw-past','base','post-visual','post-isotropic']
    op=['half','half-local','half-direct','half-direct-local','fixed4','sweep','sweep-mask','sweep-half','sweep-half-mask','sweep-dis-mask']
    visual=op[:4]+['dis'];geo=op[4:]
    def best(arr,f):return (max if f=='db' else min)(arr,key=lambda n:tbl[n][f])
    bp=best(previous,'db');be=best(previous,'epe')
    def cand(arr):
        eligible=[k for k in arr if tbl[k]['db']>=tbl[bp]['db']-.10];return best(eligible or arr,'epe'),eligible
    c,ee=cand(op);vg,ve=cand(visual);g,ge=cand(geo)
    write(D/'selection.json',dict(previous_best_rgb=bp,previous_best_track=be,practical=c,eligible=ee,visual=vg,geometry=g,eligible_geometry=ge,development=tbl))
def report(stage):
    rr=rows(stage);tbl=overall(rr);ss=read(D/'selection.json')
    def contrast(a,b):
        return {f:boot([(np.mean([w['result'][a][f]-w['result'][b][f] for w in r]))*(-1 if f=='epe' else 1) for r in rr]) for f in ('db','epe','ret')}
    def compare(a,b):return dict(candidate=a,control=b,contrast=contrast(a,b))
    p=ss['practical'];ge=ss['geometry'];vi=ss['visual']
    con={'primary_track':compare(p,ss['previous_best_track']),'primary_rgb':compare(p,ss['previous_best_rgb']),
        'depth_vs_flow':compare(ge,vi),'practical_vs_flow':compare(p,vi),
        'simple_vs_dis':compare('half','dis'),'simple_direct_vs_composed':compare('half-direct','half'),
        'simple_strict_visibility':compare('half-local','half'),'sweep_vs_fixed':compare('sweep','fixed4'),
        'sweep_mask':compare('sweep-mask','sweep'),'sweep_half':compare('sweep-half','sweep'),
        'sweep_half_mask':compare('sweep-half-mask','sweep-half'),'flow_with_true_visibility':compare('dis-visible','dis'),
        'half_with_true_visibility':compare('half-visible','half'),
        'all_gt_vs_dis':compare('p1d1v1','dis'),'all_gt_vs_primary':compare('p1d1v1',p),'all_gt_vs_previous':compare('p1d1v1',ss['previous_best_track'])}
    for i,axis in enumerate(('pose','depth','visibility')):
        pairs=[]
        for a in range(2):
            for b in range(2):
                v=[a,b];v.insert(i,0);base='p%dd%dv%d'%tuple(v);v[i]=1;new='p%dd%dv%d'%tuple(v)
                con[f'{axis}_{a}{b}']=compare(new,base);pairs.append((new,base))
        def avg(f,r):
            return np.mean([w['result'][n][f]-w['result'][o][f] for n,o in pairs for w in r])*(-1 if f=='epe' else 1)
        con[f'{axis}_factorial_average']=dict(candidate=f'true {axis}',control=f'measured {axis}',contrast={f:boot([avg(f,r) for r in rr]) for f in ('epe','db','ret')})
    q=rr[0][0];align={}
    for k in q['alignment']:
        array=[[w['alignment'][k] for w in r] for r in rr];align[k]=[float(np.mean([w[i] for r in array for w in r if w[i] is not None])) if any(w[i] is not None for r in array for w in r) else None for i in range(6)]
    timing={k:float(np.median([w['timing_ms'][k] for r in rr for w in r])) for k in q['timing_ms']}
    observations=dict(n=len(rr),windows=len(rr)*2,frames=len(rr)*24,anchors=sum(w['anchors'] for r in rr for w in r))
    write(D/(stage+'-summary.json'),dict(observations=observations,table=tbl,paired=con,alignment=align,median_timing_ms_frame=timing,depth_confident_fraction=float(np.mean([w['depth_confident_fraction'] for r in rr for w in r]))))
    if stage=='val':
        tr=con['primary_track']['contrast']['epe'][0];db=con['primary_rgb']['contrast']['db'][0]
        write(D/'gate.json',dict(candidate=p,observed_epe_reduction=tr,observed_psnr_vs_strongest=db,passes=bool(tr>=.015 and db>=-.10)))
if __name__=='__main__':
    if sys.argv[1]=='choose':choose()
    else:report(sys.argv[1])
