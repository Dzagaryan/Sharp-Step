from pathlib import Path
import json
import time
import numpy as np
HERE=Path(__file__).resolve().parent
def mean_ci(a):
    keep=np.isfinite(a);v=np.asarray(a)[keep];n=len(v)
    if not n:return dict(n=0)
    weights=np.random.default_rng(99854).multinomial(n,[1/n]*n,12000)/n
    return dict(n=n,mean=v.mean(),ci=np.quantile(weights@v,[.025,.975]).tolist(),positive=int((v>0).sum()))
def main():
    expected={f'{c:04}':json.loads((HERE.parent/'cfa-independent/images'/f'{c:04}'/'complete.json').read_text())['windows'] for c in range(1,16)}
    values=[]
    for k,windows in expected.items():
        obs=[]
        for start in windows:
            p=HERE/'scores'/k/f'{start}.json'
            while not p.is_file():time.sleep(2)
            obs.append(json.loads(p.read_text())['results'])
        values.append(obs)
    res={};arms=('base','spatial','mhc','classical','mosaic')
    pair=(('base','spatial'),('base','classical'),('mosaic','base'),('mosaic','classical'))
    for l in ('50','200','1000'):
        section={};measurements={}
        for scenario in ('0','1'):
            data={};full={}
            for arm in arms:
                by={}
                for region in ('full','moving_object','newly_visible','background'):
                    route=[];counts=[];squared=[]
                    for windows in values:
                        err=np.sum([v[scenario]['methods'][l][arm]['regions'][region] for v in windows],axis=0)
                        counts.append(err[2]);squared.append(err[0])
                        route.append(float(10*np.log10(255**2/(err[0]/err[1]))) if err[1] else np.nan)
                    q=np.array(route);measurements[scenario,arm,region]=q
                    by[region]=dict(psnr=mean_ci(q),sites=int(sum(counts)),pooled_psnr=float(10*np.log10(255**2/(sum(squared)/(3*sum(counts))))) if sum(counts) else None)
                for region in ('foreground','background'):
                    track=[v[scenario]['methods'][l][arm]['tracks'][region] for windows in values for v in windows]
                    for stat in ('epe','ret'):
                        route=[]
                        for windows in values:
                            rr=[v[scenario]['methods'][l][arm]['tracks'][region] for v in windows]
                            nn=sum(v['visible_all'] for v in rr)
                            route.append(sum(v['visible_all']*v[stat] for v in rr if v['visible_all'])/nn if nn else np.nan)
                        key=region+'_'+stat;q=np.array(route);measurements[scenario,arm,key]=q
                        by[key]=dict(result=mean_ci(q),assigned=sum(v['initial'] for v in track),visible=sum(v['visible_all'] for v in track))
                data[arm]=by
            effects={}
            for a,b in pair:
                comp={}
                for metric in data[a]:
                    d=measurements[scenario,a,metric]-measurements[scenario,b,metric]
                    if metric.endswith('epe'):d*=-1
                    comp[metric]=mean_ci(d)
                effects[a+'_vs_'+b]=comp
            section['moving' if scenario=='1' else 'fixed']=dict(methods=data,gains=effects)
        intr={}
        for a,b in pair:
            comparisons={}
            for metric in ('full','moving_object','newly_visible','background','foreground_epe','foreground_ret'):
                d=(measurements['1',a,metric]-measurements['1',b,metric])-(measurements['0',a,metric]-measurements['0',b,metric])
                comparisons[metric]=mean_ci(-d if metric.endswith('epe') else d)
            intr[a+'_vs_'+b]=comparisons
        section['moving_minus_fixed_gain']=intr;res[l]=section
    out=dict(routes=len(values),windows=sum(map(len,values)),results=res)
    (HERE/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
