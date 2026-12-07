from pathlib import Path
import csv,json,sys
import numpy as np
D=Path.cwd()
sys.path.insert(0,str(D))
from metrics import bootstrap,summary
def read(p):return list(csv.DictReader((D/p).open()))
names=json.loads((D/'selection.json').read_text())
names_rs=json.loads((D/'rectification/selection.json').read_text())
def keyed(rows):return {k:float(v) for k,v in rows.items() if k in ('sensors','commands','gain','lo','hi','low','high','percent','pct','raw','error','pred_error','true_error','delta','p95_mean','detect','raw_detect')}
best,worst=names['best'],names['worst'];p='projection_px'
effects={(r['name'],r['lead'],r['metric']):r for r in read('scores/test/effects.csv') if r['group']=='all'}
meta=np.genfromtxt(D/'arrays_causal/test/ids.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
ids=lambda h:list(zip(meta['route'][meta['lead']==h],meta['center'][meta['lead']==h]))
fam=np.array([int(k[:2]) for k,t in ids(8)])
assert all(ids(h)==ids(8) for h in [1000,20,8,4,1,-1])
with np.load(D/f'scores/test/{best}.npz') as ff: sensor=ff['mse'][0,:,2]
cross=summary(fam,sensor[meta['lead']==20],sensor[meta['lead']==1])[0]
with np.load(D/'rates/ids-20.npz') as z:tested=list(zip(z['route'],z['center']))
n=len(tested);fams=np.array([int(k[:2]) for k,t in tested]); bf=bootstrap(len(set(fams))); grids=json.loads((D/'rates/grid.json').read_text())
checks=[(5,20),(40,20),(50,20),(50,50)]
a={};visits={}
for i,s in enumerate(grids):
 m,c=s['imu'],s['cmd']
 if s['tag']=='grid' and s['exp']==20 and (m,c) in checks:
  with np.load(D/f'rates/{i:03}.npz') as z:
   err=z['mse'][list(z['models']).index('plan-film'),:,:,2].astype(float);ct=z['counts']
  a.setdefault((m,c),[]).append(np.array([np.sqrt(err[:,fams==v].mean(1)) for v in np.unique(fams)]))
  visits.setdefault((m,c),[]).append((ct[:,1]==0).mean())
gain=lambda v:dict(gain=float(v.mean()),lo=float(np.percentile(bf@v,2.5)),hi=float(np.percentile(bf@v,97.5)))
clock=[]
for k in checks:
 assert len(a[k])==2
 a[k]=np.mean(a[k],axis=0);u=a[k]
 clock.append(dict(imu=k[0],cmd=k[1],sensors=float(u[:,0].mean()),commands=float(u[:,1].mean()),zero=float(np.mean(visits[k])),**gain(u[:,0]-u[:,1])))
slowing=gain((a[40,20][:,0]-a[40,20][:,1])-(a[5,20][:,0]-a[5,20][:,1]))
bins={r['model']+'_'+r['bin']:keyed(r) for r in read('tables/rate-bins.csv') if r['group']=='all' and r['metric']==p}
rs={r['name']+'_'+r['depth']+'_'+r['path']:keyed(r) for r in read('tables/rs.csv') if r['group']=='all'}
oracle={r['name']+'_'+r['depth']+'_'+r['pred']:keyed(r) for r in read('tables/rs-oracle.csv') if r['group']=='all'}
full_ids={(k,t):i for i,(k,t,h) in enumerate(zip(meta['route'],meta['center'],meta['lead'])) if h==8}
ii=[full_ids[k,t] for k,t in tested]; iq={}
for model in (best,worst):
 with np.load(D/f'scores/test/{model}.npz') as z: vec=z['mse'][1,ii,2].astype(float)
 iq[model]=float(np.mean([np.sqrt(vec[fams==v].mean()) for v in set(fams)]))
rscount=sum(rs[method+'_'+dep+'_worst']['error']>rs[method+'_'+dep+'_best']['error']>rs[method+'_'+dep+'_true']['error'] for dep in ('truth','stereo') for method in names_rs['score'])
assert rscount==20 and n==808 and len(fam)==5188 and names_rs['top3']==['differential','se3-bspline','local-accel']
print('808 paired path input projection errors',iq,'clock contrast',slowing)
obj=dict(e={h+'_'+m:keyed(r) for (na,h,m),r in effects.items() if na==best},cutoff=dict(gain=cross[2],lo=cross[3],hi=cross[4]),clocks=clock,slowing=slowing,bins=bins,rs=rs,oracle=oracle,iq=iq,top=names_rs['top3'],best=best,worst=worst)
(Path(__file__).parent/'numbers.json').write_text(json.dumps(obj,default=float))
