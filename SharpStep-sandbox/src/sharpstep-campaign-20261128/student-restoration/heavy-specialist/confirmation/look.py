"""Registered route-clustered sequential look; refuses partial or unauthorized openings."""
import argparse
import collections
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import norm, t

HERE=Path(__file__).resolve().parent
STAGES={90:(.0025,180),180:(.005,360),360:(.0175,None)}
NOMINAL=360
METHODS=('candidate','deepgyro','inverse','shuffled','continued','equal','rgb','rgb_inverse','first_blind','photon')
IDS=list(range(7,150,15))

def read(p):
    return json.loads(p.read_text())

def write(p,data):
    temp=p.with_suffix('.partial');temp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n');temp.replace(p)

def route_delta(v,alpha):
    a=np.array(v,dtype=float)
    if len(a)<2:return None
    m=float(a.mean());sd=float(a.std(ddof=1))
    half=t.ppf(1-alpha,len(a)-1)*sd/math.sqrt(len(a))
    return dict(n=len(a),mean=m,sd=sd,limits=[float(m-half),float(m+half)],
                favorable=int((a>0).sum()),q05=float(np.quantile(a,.05)),q95=float(np.quantile(a,.95)))

def strong_ratio(energies,alpha):
    e=np.asarray(energies,dtype='f8')
    if len(e)<2 or e[:,1].sum()<=0:return None
    n=len(e)
    y,x=(e/e[:,1].mean()).T
    xbar=x.mean();ybar=y.mean();ratio=ybar/xbar
    influence=(y-ratio*x)/xbar
    critical=t.ppf(1-alpha,n-1)**2/n
    vy,cov,vx=np.cov(np.vstack([y,x]))[[0,0,1],[0,1,1]]
    a=xbar*xbar-critical*vx;b=-2*(ybar*xbar-critical*cov);c=ybar*ybar-critical*vy
    disc=b*b-4*a*c
    limits=None
    if a>0 and disc>=-1e-12:
        rlow=(-b-math.sqrt(max(0.,disc)))/(2*a)
        rhigh=(-b+math.sqrt(max(0.,disc)))/(2*a)
        limits=[float(1-rhigh),float(1-rlow)]
    return dict(n=n,strong_routes=int((e[:,1]>0).sum()),point=float(1-ratio),
                sd_influence=float(influence.std(ddof=1)),limits=limits,
                candidate_sse=float(e[:,0].sum()),inverse_sse=float(e[:,1].sum()))

def conditional_power(mean,sd,n,projected,margin,point_threshold=None):
    if projected<=n:return None
    sd=max(float(sd),1e-14)
    cutoff=margin+t.ppf(1-.0175,projected-1)*sd/np.sqrt(projected)
    if point_threshold is not None:cutoff=max(cutoff,point_threshold)
    return float(norm.cdf((mean-cutoff)*projected/(sd*np.sqrt(projected-n))))

def db(numerator,denominator):
    return float(10*np.log10((255.**2)*denominator/numerator))

def collapse(routes):
    out=[]
    for item in routes:
        rows=item['rows']
        if not rows:continue
        k=item['id'];strong=[r for r in rows if r['strong']]
        summary=dict(id=k,surface=item['surface'],profile=item['profile'],status=item['status'],frames=len(rows),
                     strong=len(strong),methods={},strong_sse={})
        for m in METHODS:
            values=[r['methods'][m] for r in rows]
            energy=sum(f['sse'] for f in values);n=sum(f['n'] for f in values)
            method={p:float(np.mean([f[p] for f in values])) for p in ('psnr','crop8','ssim','mse')}
            method['pooled']=db(energy,n)
            summary['methods'][m]=method
            summary['strong_sse'][m]=float(sum(r['methods'][m]['sse'] for r in strong))
        out.append(summary)
    return out

def obj(rows,n_assign,alpha):
    n=len(rows)
    if n<2:return dict(eligible=n,pass_all=False,early_futility=[],reason='fewer than two eligible routes')
    values={}
    for m in ('psnr','pooled'):
        values[m]=route_delta([r['methods']['candidate'][m]-r['methods']['deepgyro'][m] for r in rows],alpha)
    reduction=strong_ratio([[r['strong_sse']['candidate'],r['strong_sse']['inverse']] for r in rows],alpha)
    projected=max(n,math.floor(NOMINAL*n/n_assign))
    cond={}
    passed=[]
    futile=[]
    for tag,d in values.items():
        passed.append(d['limits'][0]>-.10)
        if d['limits'][1]<-.10:futile.append(f'{tag}: upper limit below margin')
        power=conditional_power(d['mean'],d['sd'],n,projected,-.10)
        cond[tag]=power
        if power is not None and power<.10:futile.append(f'{tag}: conditional power under .10')
    if reduction is not None:
        ci=reduction['limits']
        passed.append(bool(ci is not None and ci[0]>0 and reduction['point']>=.13))
        if ci is not None and ci[1]<=0:futile.append('strong: upper benefit limit not above zero')
        power=conditional_power(reduction['point'],reduction['sd_influence'],n,projected,0.,.13)
        cond['strong']=power
        if power is not None and power<.10:futile.append('strong: conditional power under .10')
    else:
        passed.append(False);cond['strong']=None
    return dict(eligible=n,strong_frames=sum(r['strong'] for r in rows),zero_strong_routes=sum(r['strong']==0 for r in rows),
        estimands=values,strong_reduction=reduction,projected_eligible_at_360=projected,conditional_power=cond,
        pass_all=all(passed),early_futility=futile)

def secondary(rows,raw):
    if not rows:return {}
    out={}
    for m in METHODS:
        out[m]={k:float(np.mean([r['methods'][m][k] for r in rows])) for k in ('psnr','pooled','crop8','ssim','mse')}
    pairs={}
    for m in METHODS[1:]:
        pairs[m]={k:route_delta([r['methods']['candidate'][k]-r['methods'][m][k] for r in rows],.025)
                  for k in ('psnr','pooled','crop8','ssim')}
    groups={}
    for name in ('surface','profile'):
        groups[name]={}
        for value in sorted({r[name] for r in rows}):
            sel=[r for r in rows if r[name]==value]
            groups[name][value]=dict(n=len(sel),strong_frames=sum(r['strong'] for r in sel),
               d_mean_teacher=float(np.mean([r['methods']['candidate']['psnr']-r['methods']['deepgyro']['psnr'] for r in sel])),
               d_pooled_teacher=float(np.mean([r['methods']['candidate']['pooled']-r['methods']['deepgyro']['pooled'] for r in sel])),
               strong_reduction=strong_ratio([[r['strong_sse']['candidate'],r['strong_sse']['inverse']] for r in sel],.025))
    strata={}
    for label,flag in [('lower',False),('strong',True)]:
        f=[r for route in raw for r in route['rows'] if r['strong']==flag]
        if not f:continue
        strata[label]=dict(frames=len(f),route_count=sum(any(r['strong']==flag for r in rs['rows']) for rs in raw),
          means={m:dict(frame_psnr=float(np.mean([r['methods'][m]['psnr'] for r in f])),
                         full_mse=float(np.mean([r['methods'][m]['mse'] for r in f]))) for m in METHODS})
    return dict(means=out,descriptive_paired_differences=pairs,by=groups,by_causal_motion=strata)

def sensitivity(raw,n,complete):
    total=sum(len(r['rows']) for r in raw)
    miss=10*n-total
    out=dict(missing_frames=miss,assignments_other_than_complete=n-len(complete))
    if not miss:return out
    observed_delta=sum(r['methods']['candidate']['psnr']-r['methods']['deepgyro']['psnr'] for x in raw for r in x['rows'])
    out['absent_frame_average_db_at_mean_margin']=(-.1*10*n-observed_delta)/miss
    if n>len(complete):
        known=sum(r['methods']['candidate']['pooled']-r['methods']['deepgyro']['pooled'] for r in complete)
        out['mean_pooled_db_needed_in_noncomplete_routes_at_margin']=(-.1*n-known)/(n-len(complete))
    f=[r for x in raw for r in x['rows'] if r['strong']]
    out['missing_strong_13pct_break_even_sum_candidate_sse_minus_087_inverse']=float(
          sum(.87*r['methods']['inverse']['sse']-r['methods']['candidate']['sse'] for r in f))
    return out

def run(root,n):
    alpha,nxt=STAGES[n]
    if n!=90:
        prior=read(root/f'look-{90 if n==180 else 180}.json')
        if prior['decision']!='continue' or prior['next']!=n:raise SystemExit('Previous stage did not authorize continuation')
    keys=[f'{i:04}' for i in range(1,n+1)]
    required=[root/f'scores/{k}.json' for k in keys]+[root/f'outcomes/{k}.json' for k in keys]+[root/'cpu.json']
    if not all(p.is_file() for p in required):raise SystemExit('Incomplete assigned stage; no outcome or metric opened')
    from hashlib import sha256
    frozen=sha256((HERE.parent/'portable/FROZEN.json').read_bytes()).hexdigest()
    cpu=read(root/'cpu.json');assert cpu['frozen_sha256']==frozen
    design={str(c['clip_id']):c for c in read(root/'design.json')['clips']}
    raw=[]
    for k in keys:
        s=read(root/f'outcomes/{k}.json');rows=read(root/f'scores/{k}.json')
        count=s['eligible_frames'];ids=[r['frame'] for r in rows]
        assert sorted(ids)==ids and len(ids)==len(set(ids)) and set(ids).issubset(IDS)
        if isinstance(count,int):assert len(rows)==count
        else:assert sorted(count)==ids
        assert s['status'] in ('complete','native_reset_prefix','zero_observations')
        if s['status']=='complete':assert ids==IDS
        if s['status']=='zero_observations':assert not ids
        for r in rows:
            assert r['frozen_sha256']==frozen and set(r['methods'])==set(METHODS) and r['last_gyro_time_s']<=r['close_s']+1e-10
            assert bool(r['strong'])==(r['p75_px']>=2.2360680103302)
            if not r['strong']:assert r['methods']['candidate']['rgb_sha256']==r['methods']['inverse']['rgb_sha256']
        raw.append(dict(id=k,status=s['status'],surface=design[k]['surface'],profile=design[k]['profile'],rows=rows))
    summaries=collapse(raw);full=[r for r in summaries if r['status']=='complete']
    status=collections.Counter(r['status'] for r in raw)
    available=sum(len(r['rows']) for r in raw);coverage=available/(n*10)
    observed=obj(summaries,n,alpha);complete=obj(full,n,alpha)
    cpu_pass=cpu['median_speed_ratio']>=3 and cpu['candidate_p95_ms']<=20
    success=cpu_pass and coverage>=.95 and observed['pass_all'] and complete['pass_all']
    futility=(not cpu_pass) or bool(observed['early_futility'] or complete['early_futility'])
    decision='success' if success else 'not_established' if n==NOMINAL else 'futility' if futility else 'continue'
    result=dict(assigned=n,counts=dict(status),available_frames=available,assigned_frames=10*n,coverage=coverage,
       alpha_one_sided=alpha,observed=observed,complete=complete,decision=decision,next=nxt if decision=='continue' else None,
       cpu_pass=cpu_pass,cpu_ratio=cpu['median_speed_ratio'],candidate_p95_ms=cpu['candidate_p95_ms'],
       secondary=secondary(summaries,raw),missing_sensitivity=sensitivity(raw,n,full),route_summaries=summaries)
    write(root/f'look-{n}.json',result)
    print(json.dumps({k:result[k] for k in ('assigned','coverage','observed','decision','next','cpu_pass')},indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--n',type=int,choices=STAGES,required=True)
    a=p.parse_args();run(a.root.resolve(),a.n)
