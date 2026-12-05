"""Equal lights and noise draws within route, then equal weight for independent physical states."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
N=['fixed8','fixed20','frame-S','frame-F','frame-B','L','S','F','B','light-oracle']
RIVALS=['fixed8','fixed20','frame-S','L','S'];K=['epe','retention','full_db','crop_db'];LIGHT=[50,200,1000,5000]
def read(p):return json.loads(p.read_text())
def mean(x):
    x=[a for a in x if a is not None];return float(np.mean(x)) if x else None
def estimation(x):
    x=[a for a in x if a is not None];n=len(x)
    if not n:return dict(n=0,mean=None,ci95=None)
    mu=float(np.mean(x));d=float(t.ppf(.975,n-1)*np.std(x,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mu,ci95=[mu-d,mu+d] if n>1 else None)
def scalar(z,sub):
    ww=[w for w in z['windows'] if sub=='all' or w['ray']>=1.9910740651307515];good=[w for w in ww if w['support']]
    ids=range(150) if sub=='all' else [i for w in ww for i in range(w['first'],w['first']+12)]
    vals={}
    for n in N:
        vals[n]=dict(epe=mean([w['scores'][n]['epe_px192'] for w in good]),retention=mean([w['scores'][n]['retention'] for w in good]),
              full_db=mean([z['photos'][n][i][0] for i in ids]),crop_db=mean([z['photos'][n][i][1] for i in ids]),short=mean([z['schedules'][n][i]==8 for i in ids]))
    return vals,dict(assigned=len(ww),eligible=len(good),points=sum(w['support'] for w in good),frames=len(ids))
def main(root):
    rr={p.stem:read(p)['records'] for p in sorted((root/'scores').glob('*.json'))};assert len(rr)==4
    report={};obs={}
    for l in LIGHT:
        vals={};dig={}
        for name,records in rr.items():
            pair=[records[f'{l}-{x}'] for x in (0,710053)]
            vals[name]={m:float(np.mean([r['diagnostics'][m]['estimated_e8_median'] for r in pair])) for m in ('L','S','F','B')}
            dig[name]=[float(np.mean([e['raw_channel_mean_by_ms'][j] for e in pair])) for j in (0,1)]
        allobs=[(v[2],l) for rec in rr.values() for o in (0,710053) for v in rec[f'{l}-{o}']['sources']['L'] if v is not None]
        bins=np.array(LIGHT)
        ncorrect=sum(bins[np.argmin(np.abs(np.log(bins)-e))]==true for e,true in allobs)
        obs[str(l)]=dict(by_state=vals,green_means_by_ms=dig,nearest_log_accuracy=ncorrect/len(allobs),n_readouts=len(allobs))
    for level in ['range',*map(str,LIGHT)]:
        lights=LIGHT if level=='range' else [int(level)]
        report[level]={}
        for group in ('all','high'):
            states={};cov={}
            for name,records in rr.items():
                polls=[scalar(records[f'{light}-{offset}'],group) for light in lights for offset in (0,710053)]
                cov[name]=polls[0][1];assert all(e[1]==cov[name] for e in polls)
                states[name]={n:{k:mean([v[0][n][k] for v in polls]) for k in K+['short']} for n in N}
            abs={n:{k:estimation([v[n][k] for v in states.values()]) for k in K+['short']} for n in N}
            best=min(RIVALS,key=lambda n:(abs[n]['epe']['mean'],-abs[n]['retention']['mean'],-abs[n]['full_db']['mean'],-abs[n]['crop_db']['mean'],n))
            delta={}
            for a,b in [(a,b) for a in ('F','S','L','B','light-oracle') for b in N if b!=a]:
                row={}
                for k in K:
                    v=[(d[b][k]-d[a][k]) if k=='epe' else d[a][k]-d[b][k] for d in states.values() if d[a][k] is not None and d[b][k] is not None]
                    row[k]=estimation(v)
                delta[a+' vs '+b]=row
            total={k:sum(v[k] for v in cov.values()) for k in ('eligible','assigned','points','frames')}
            gates={}
            for rival in dict.fromkeys(['S',best]):
                u=delta['F vs '+rival]
                gates[rival]={label:all((u[k]['mean'] if label=='point' else u[k]['ci95'][0])>=thr for k,thr in zip(K,(.02,-.03,-.1,-.1),strict=True)) for label in ('point','lower95')}
            report[level][group]=dict(best=best,coverage=total,states=states,absolute=abs,delta=delta,gates=gates)
    times=[x for p in (root/'timing').glob('bridge-*.json') for x in read(p)]
    model=read(root/'model.json');out=dict(groups=report,observer=obs,model=model,noise_feature_cost=dict(n=len(times),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95,method='inverted_cdf'))))
    (root/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    with (root/'frame-decisions.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['clip','light_eval_only','noise','frame','method','chosen_ms','source_frame','source_shutter_ms','log_observed_e8','source_ready_s','bucket'])
        for name,records in rr.items():
            for v,r in records.items():
                l,o=v.split('-')
                for m in ('L','S','F','B'):
                    for i,(ms,e) in enumerate(zip(r['schedules'][m],r['sources'][m],strict=True)):w.writerow([name,l,o,i,m,ms,*(e or [None]*5)])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE);main(p.parse_args().root)
