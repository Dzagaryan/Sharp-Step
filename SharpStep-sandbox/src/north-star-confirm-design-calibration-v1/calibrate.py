"""Estimate design power from explicitly permitted, paired training routes only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

HOME=Path(__file__).resolve().parent
SOURCE=HOME.parent/'north-star-causal-affine-original-corpus-transfer-v1/canonical/scores'
NGRID=[12,18,24,36,48,64,80,96,128,160,192,256,320,384,512,640,768,1024,1536,2048,3072,4096]
ALT_E=[.03,.04,.05,.075,.10]
ALT_R=[-.02,0.,.02]
LEVELS={'single':.025,'simultaneous7':.025/7}
SUBSETS=['all','high','high_assigned']
ROUNDS=10000
Q=1.9910740651307515
PROXIES={'photo':(('sharp','affine'),('raw','affine')),
         'tracker':(('raw','affine'),('raw','LK'))}

def inputs():
    clips=[]
    for i in range(1,41):
        path=SOURCE/f'{i:02d}.json'
        clip=json.loads(path.read_text())
        assert clip['split']=='train' and clip['clip']==f'{i:02d}' and len(clip['windows'])==12
        clips.append(clip)
    assert len({c['seed'] for c in clips})==40
    return clips

def route_arrays(clips,proxy,subset):
    candidate,reference=PROXIES[proxy]
    rows=[]
    for clip in clips:
        windows=[w for w in clip['windows'] if subset=='all' or w['ray']>=Q]
        supported=[w for w in windows if w['eligible']>0]
        get=lambda w,method:w['streams'][method[0]][method[1]]
        e=np.array([get(w,reference)['epe']-get(w,candidate)['epe'] for w in supported])
        r=np.array([get(w,candidate)['retention']-get(w,reference)['retention'] for w in supported])
        rows.append(dict(id=clip['clip'],assigned=len(windows),ok=len(supported),points=sum(w['eligible'] for w in supported),
                         x=None if len(e)==0 else float(e.mean()),y=None if len(r)==0 else float(r.mean())))
    return rows

def fit(rows,subset):
    xy=np.array([[r['x'],r['y']] for r in rows],dtype=float)
    ok=np.isfinite(xy[:,0]);assert np.array_equal(ok,np.isfinite(xy[:,1]))
    weight=np.array([r['ok']/max(r['assigned'],1) if subset=='high_assigned' else int(r['ok']>0) for r in rows])
    mask=(np.ones(len(rows)) if subset=='high_assigned' else ok.astype(float))
    mean=xy[ok].mean(axis=0)
    errors=np.where(ok[:,None],xy-mean,0)
    original=np.nan_to_num(xy)*weight[:,None]
    cov=np.cov(original[mask>0],rowvar=False)
    measured=dict(n_routes=len(rows),measurable_routes=int(ok.sum()),assigned_windows=sum(r['assigned'] for r in rows),
                  supported_windows=sum(r['ok'] for r in rows),qualified_points=sum(r['points'] for r in rows),
                  support_mean_weight=float(weight.mean()),mean=original[mask>0].mean(axis=0).tolist(),covariance=cov.tolist(),
                  sd=np.sqrt(np.diag(cov)).tolist(),zero_support=[r['id'] for r in rows if r['ok']==0])
    return mask,weight,errors,measured

def summary_route_distribution(counts,mask,values,critical):
    """Rows are entire-route bootstrap trials; columns are fixed location shifts."""
    n=counts@mask
    good=n>=2
    mean=counts@values/np.maximum(n[:,None],1)
    sq=counts@np.square(values)
    sample_var=np.maximum(sq-n[:,None]*mean**2,0)/np.maximum(n[:,None]-1,1)
    stderr=np.sqrt(sample_var/np.maximum(n[:,None],1))
    bounds=mean-critical[n.astype(int),None]*stderr
    bounds[~good]=-np.inf
    return bounds

def power_threshold(nsample=ROUNDS):
    z=stats.norm.ppf(.975)
    counts=np.arange(nsample+1);f=counts/nsample
    lower=(f+z*z/(2*nsample)-z*np.sqrt(f*(1-f)/nsample+z*z/(4*nsample**2)))/(1+z*z/nsample)
    return {str(p):int(np.flatnonzero(lower>=p)[0]) for p in [.8,.9]}

def save_n(minima,key,success,n,thresholds):
    for goal,count in thresholds.items():
        if success>=count and minima[key][goal] is None:
            minima[key][goal]=n

def exact_deadline(n,p,alpha):
    """Reject H0 p=.95 when Clopper–Pearson lower bound reaches .95."""
    k=int(stats.binom.isf(alpha,n,.95))+1
    return float(stats.binom.sf(k-1,n,p))

def sample_size_nct(sd,true,effect,alpha):
    if true<=effect or sd<=0:return {str(k):None for k in [.8,.9]}
    n=np.asarray(NGRID)
    prob=stats.nct.sf(stats.t.isf(alpha,n-1),n-1,(true-effect)*np.sqrt(n)/sd)
    return {str(k):next((NGRID[j] for j in range(len(NGRID)) if prob[j]>=k),None) for k in [.8,.9]}

def main(out):
    clips=inputs()
    sets={};study={}
    for proxy in PROXIES:
        for subset in SUBSETS:
            key=proxy+'_'+subset
            rows=route_arrays(clips,proxy,subset)
            mask,weight,err,meas=fit(rows,subset)
            X=weight[:,None]*(err[:,0:1]+np.array(ALT_E))
            Y=weight[:,None]*(err[:,1:2]+np.array(ALT_R))
            sets[key]=(mask,X,Y)
            study[key]={'measured':meas,'routes':rows,'model_population_e':X.sum(0).tolist(),'model_population_r':Y.sum(0).tolist()}
            for k in ('model_population_e','model_population_r'):
                study[key][k]=[v/mask.sum() for v in study[key][k]]
            study[key]['normal_routes_only']={level:{str(v):sample_size_nct(meas['sd'][0],v,.02,alpha) for v in ALT_E}
                                              for level,alpha in LEVELS.items()} if subset!='high_assigned' else None
    thresholds=power_threshold()
    grid={};minima={};rng=np.random.default_rng(261126901)
    critical={}
    for lv,a in LEVELS.items():
        t=np.full(max(NGRID)+1,np.inf);t[2:]=stats.t.isf(a,np.arange(1,max(NGRID)));critical[lv]=t
    for n in NGRID:
        draws=rng.multinomial(n,[1/40]*40,size=ROUNDS).astype(float)
        for key,(mask,X,Y) in sets.items():
            for level in LEVELS:
                with np.errstate(invalid='ignore'):
                    be=summary_route_distribution(draws,mask,X,critical[level])>=.02
                    br=summary_route_distribution(draws,mask,Y,critical[level])>=-.03
                for mode,values in [('e',be),('r',br),('joint',(be[:,:,None]&br[:,None,:]).reshape(ROUNDS,-1))]:
                    code='/'.join([key,level,mode])
                    hits=values.sum(axis=0).astype(int).tolist()
                    grid.setdefault(code,{})[str(n)]=hits
                    for j,v in enumerate(hits):
                        k=code+'/'+str(j)
                        minima.setdefault(k,{'0.8':None,'0.9':None})
                        save_n(minima,k,v,n,thresholds)
    deadline={}
    for level,a in LEVELS.items():
        for rate in [.95,.97,.99]:
            for u in [0,.02,.05]:
                pi=rate*(1-u)
                def usable(fun):
                    return {str(p):next((n for n in NGRID if fun(n)>=p),None) for p in [.8,.9]}
                entry=dict(effective=pi,one_random_frame_exact=usable(lambda n:exact_deadline(n,pi,a)),all60={})
                for icc in [0.,.05,.20]:
                    sd=np.sqrt(pi*(1-pi)*(1+59*icc)/60)
                    entry['all60'][str(icc)]=sample_size_nct(sd,pi,.95,a)
                deadline[f'{level}/{rate}/{u}']=entry
    # Three-way bounds: predefined illustration, mean gain .05, retention 0, deadlines .97, no unknown,
    # intraroute correlation .05; half-open subset chosen by scientific question.
    frechet=[]
    dpi=.97;icc=.05;sd=np.sqrt(dpi*(1-dpi)*(1+59*icc)/60)
    for n in NGRID:
        for lvl,alpha in LEVELS.items():
            pd=float(stats.nct.sf(stats.t.isf(alpha,n-1),n-1,(dpi-.95)*np.sqrt(n)/sd))
            for sub in ['all','high','high_assigned']:
                p=grid['photo_'+sub+'/'+lvl+'/joint'][str(n)][2*3+1]/ROUNDS
                frechet.append(dict(n=n,subset=sub,level=lvl,optical=p,deadlines=pd,
                                    lower=max(0,p+pd-1),upper=min(p,pd)))
    out.write_text(json.dumps(dict(roi_units=['px192','fraction'],routes=40,mc_replicates=ROUNDS,
        grid=NGRID,alternative_epe=ALT_E,alternative_retention=ALT_R,alpha=LEVELS,
        mc_pass_counts=thresholds,data=study,pass_counts=grid,min_n=minima,deadlines=deadline,
        three_way_bounds=frechet),sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
