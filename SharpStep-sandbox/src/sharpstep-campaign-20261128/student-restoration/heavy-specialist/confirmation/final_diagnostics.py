"""Post-stop diagnosis on the frozen 90 routes, without fitting any new model or gate."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import t

def read(p):return json.loads(p.read_text())
def main(root):
    look=read(root/'look-90.json');assert look['decision']=='futility'
    methods=['candidate','deepgyro','inverse','shuffled','continued','rgb_inverse']
    acc={name:{m:np.zeros(5,dtype='f8') for m in methods} for name in ['strong','lower']}
    comparison=[];tails=[];ratios=[]
    for rs in look['route_summaries']:
        k=rs['id'];path=root/f'scores/{k}.json';records=read(path);flags=np.array([r['strong'] for r in records])
        summaries=[[r['methods'][m]['mse'] for m in ['candidate','deepgyro','inverse']] for r in records]
        arr=np.asarray(summaries)
        comparison.append((flags,arr[:,0],arr[:,1]))
        ratios.append([arr[flags,0].sum(),arr[flags,2].sum()])
        with np.load(root/f'frames/{k}.npz') as z:
            blur=z['raw'].astype('f4');sharp=z['sharp'].astype('f4')
        direction=sharp-blur
        axis=np.sum(direction**2,axis=(1,2,3),dtype='f8')
        assert np.all(axis>0)
        with np.load(root/f'scores/rgb/{k}.npz') as z:
            for m in methods:
                img=z[m].astype('f4');error=img-sharp
                coeff=np.sum((img-blur)*direction,axis=(1,2,3),dtype='f8')/axis
                energy=np.sum(error**2,axis=(1,2,3),dtype='f8')
                aligned=axis*(coeff-1)**2
                for j in range(len(records)):
                    acc['strong' if flags[j] else 'lower'][m]+=np.array([coeff[j]*axis[j],axis[j],aligned[j],energy[j],error[j].size])
        for r in records:
            scores={m:r['methods'][m]['psnr'] for m in methods}
            tails.append(dict(id=k,frame=r['frame'],surface=rs['surface'],profile=rs['profile'],
                 strong=r['strong'],p75_px=r['p75_px'],delta_teacher=scores['candidate']-scores['deepgyro'],
                 delta_inverse=scores['candidate']-scores['inverse'],psnr=scores))
    decomposition={}
    for g in acc:
        decomposition[g]={m:dict(projected_fraction=a/b,aligned_mse=c/e,orthogonal_mse=(d-c)/e,total_mse=d/e)
                          for m,(a,b,c,d,e) in acc[g].items()}
    delta=lambda q:np.array([10*np.log10(y.mean()/np.where(f,x*q,x).mean()) for f,x,y in comparison])
    alpha=look['alpha_one_sided'];crit=t.ppf(1-alpha,len(comparison)-1)
    fun=lambda q:float(delta(q).mean())
    bound=lambda q:float(delta(q).mean()-crit*delta(q).std(ddof=1)/np.sqrt(len(comparison)))
    budget={k:1-brentq(lambda q:f(q)+.10,.4,1.1) for k,f in [('additional_fraction_heavy_mse_for_point_minus_010',fun),
                                                                   ('additional_fraction_heavy_mse_for_look90_lower_minus_010',bound)]}
    # Independent inversion of the test defining Fieller upper and lower endpoints.
    y,x=np.asarray(ratios).T
    def score(r):
        diff=y-r*x
        return diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff)))
    lower=1-brentq(lambda rr:score(rr)+crit,.5,1.3)
    upper=1-brentq(lambda rr:score(rr)-crit,.5,1.3)
    np.testing.assert_allclose([lower,upper],look['observed']['strong_reduction']['limits'],rtol=0,atol=2e-11)
    allv=[r['delta_teacher'] for r in tails]
    residual={'quantiles_vs_teacher':dict(zip(['q01','q05','median','q95','q99'],np.quantile(allv,[.01,.05,.5,.95,.99]).tolist())),
        'below_minus_1':int(np.sum(np.array(allv)<-1)), 'above_plus_1':int(np.sum(np.array(allv)>1)),
        'worst_vs_teacher':sorted(tails,key=lambda r:r['delta_teacher'])[:4],
        'worst_vs_prior':sorted(tails,key=lambda r:r['delta_inverse'])[:4],
        'best_vs_prior':sorted(tails,key=lambda r:r['delta_inverse'],reverse=True)[:4]}
    out=dict(look=90,post_stop=True,projection=decomposition,remaining_error_budget=budget,
        recomputed_fieller_limits=[lower,upper],tails=residual)
    (root/'post-stop-diagnostics.json').write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(dict(projection=decomposition['strong'],remaining_error_budget=budget,
                          tails=residual['quantiles_vs_teacher'],below_minus_1=residual['below_minus_1'],above_plus_1=residual['above_plus_1'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);a=p.parse_args();main(a.root)
