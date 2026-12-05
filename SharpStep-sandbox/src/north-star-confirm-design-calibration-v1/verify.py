"""Independent route-by-route bootstrap and TRAIN-only source verification on E31."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import t, binom, beta
H=Path(__file__).resolve().parent
P=H.parent/'north-star-causal-affine-original-corpus-transfer-v1'
r=json.loads((H/'results.json').read_text())
chain=[]
routes=[]
for i in range(1,41):
    a=P/'canonical/scores'/f'{i:02d}.json';b=P/'repeat/scores'/f'{i:02d}.json'
    ax=a.read_bytes()
    assert ax==b.read_bytes()
    chain.append(hashlib.sha256(ax).hexdigest()+'  '+str(a.relative_to(P)))
    d=json.loads(ax)
    assert d['split']=='train'
    routes.append(d)
(H/'train-scores.sha256').write_text('\n'.join(chain)+'\n')
rng=np.random.default_rng(198041)
report=[]
for sub in ['all','high','high_assigned']:
    rows=[]
    for route in routes:
        windows=[w for w in route['windows'] if sub=='all' or w['ray']>=1.9910740651307515]
        pairs=[]
        for w in windows:
            if not w['eligible']:continue
            raw=w['streams']['raw']['affine'];sh=w['streams']['sharp']['affine']
            pairs.append([raw['epe']-sh['epe'],sh['retention']-raw['retention']])
        xy=[None,None] if not pairs else np.mean(pairs,axis=0)
        rows.append([*xy,len(pairs)/max(1,len(windows))])
    a=np.array(rows,float);d=a[:,:2]
    a[:,:2]=d-np.nanmean(d,axis=0)+np.array([.05,0])
    if sub=='high_assigned':
        a[:,:2]=np.nan_to_num(a[:,:2])*a[:,2:3]
    for n in [96,512]:
        success=np.zeros(3,int);nmc=5000
        for j in range(0,nmc,100):
            z=a[rng.integers(40,size=(100,n)),:2];nn=np.isfinite(z[:,:,0]).sum(axis=1)
            bound=np.nanmean(z,axis=1)-np.nanstd(z,axis=1,ddof=1)*t.ppf(.975,nn-1)[:,None]/np.sqrt(nn)[:,None]
            hit=(bound>=np.array([.02,-.03]))
            success+=np.r_[hit.sum(axis=0),(hit[:,0]&hit[:,1]).sum()]
        expected=np.array([r['pass_counts'][f'photo_{sub}/single/{k}'][str(n)][i] for k,i in [('e',2),('r',1),('joint',7)]])/10000
        observed=success/nmc
        assert np.max(abs(expected-observed))<.03,(sub,n,expected,observed)
        report.append(dict(subset=sub,n=n,expected=expected.tolist(),independent=observed.tolist()))
for n in (24,80,160,512,1024):
    for a in (.025,.025/7):
        k=int(binom.isf(a,n,.95))+1
        direct=next((i for i in range(1,n+1) if beta.ppf(a,i,n+1-i)>=.95),n+1)
        assert k==direct
(H/'verification.json').write_text(json.dumps(dict(verified_train_canonical_repeat=40,independent_power=report,
    exact_binomial_thresholds_checked=10,max_mc_difference=max(abs(a-b) for c in report for a,b in zip(c['expected'],c['independent']))),indent=1,sort_keys=True)+'\n')
