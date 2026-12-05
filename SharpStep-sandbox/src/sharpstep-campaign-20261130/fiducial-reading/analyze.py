"""Fresh-world paired inference with explicitly counted negative worlds, rejected times and corner errors."""
import numpy as np
from paths import H,NEW,read,write
from metrics import get,aggregate,ratios,COLS
F=read(H/'frozen.json')
def compare(tab,baseline,candidate):
 keys=sorted(set(tab[baseline]['individual'])&set(tab[candidate]['individual']));a=np.array([tab[baseline]['individual'][k] for k in keys]);b=np.array([tab[candidate]['individual'][k] for k in keys]);assert np.array_equal(a[:,0],b[:,0]);pos=a[:,0]>0
 def effect(x,den,sign,pos_,nboot=20000):
  n=pos_.sum()
  if not n:return dict(n=0)
  v=sign*(b[pos_,x]/b[pos_,den]-a[pos_,x]/a[pos_,den]);rng=np.random.default_rng(3493102);wt=rng.multinomial(n,[1/n]*n,nboot)/n
  return dict(n=int(n),mean=v.mean(),ci=np.quantile(wt@v,[.025,.975]).tolist(),positive_zero_negative=[int((v>1e-10).sum()),int((abs(v)<=1e-10).sum()),int((v< -1e-10).sum())])
 return dict(useful=effect(1,0,1,pos),correct=effect(2,0,1,pos),false_gain=effect(5,6,-1,(a[:,6]>0)&(b[:,6]>0)),cold=effect(12,11,1,(a[:,11]>0)&(b[:,11]>0)),once=effect(14,13,1,(a[:,13]>0)&(b[:,13]>0)),conditional_corner_gain=effect(3,4,-1,(a[:,4]>0)&(b[:,4]>0)))
def pairs(phase):
 methods=[F['chosen'][m] for m in ['raw','photon','four','bmfour','compact','full']];ab=[F['classical'],F['network']];ex={}
 for f in sorted((H/'events'/phase).glob('*.json')):
  key=f.stem;e=read(f);gt=read(H/'captures'/phase/key/'truth.json') if e['available'] else None
  if gt is None:continue
  c=[]
  for light in (50,200):
   left,right=[e['arms'][m+'/'+str(light)] for m in ab];anchors=[]
   for j,marks in enumerate(gt):
    p=[{a['id']:np.array(a['corners']) for a in v[j]} for v in [left,right]]
    for m in marks:
     if m['eligible']:
      vec=[np.linalg.norm(q[m['id']]-m['corner'],axis=1).mean() if m['id'] in q else None for q in p]
      anchors.append((j,m['id'],vec))
      if all(v is not None and v<5 for v in vec):c.append(vec)
   ex[key+'/'+str(light)]=anchors
 common=[v for aa in ex.values() for _,_,v in aa if all(k is not None and k<5 for k in v)];cc=np.array(common)
 summary=dict(paired_corner_comparable_instances=len(cc),both_means=cc.mean(0).tolist() if len(cc) else None,gain=float(np.mean(cc[:,0]-cc[:,1])) if len(cc) else None)
 for n,tol in [('1px',1),('2px',2),('3px',3)]:
  arr=[];n_cases=[]
  for k in sorted({s.split('/')[0] for s in ex}):
   a=[v for l in [50,200] for _,_,v in ex[k+'/'+str(l)]];n_cases+=a
   if a:arr.append(np.mean([[f is not None and f<=tol for f in v] for v in a],axis=0))
  summary[n]=np.mean(arr,axis=0).tolist()
 return summary
def main():
 data=get('fresh');assert len(data)==30;tab=aggregate(data);base=F['classical'];can=F['network'];comparisons={k:compare(tab,k,can) for k in tab if not k.startswith('sharp/')}
 stats=comparisons[base]['useful'];tech=(stats['mean']>=.05 and stats['ci'][0]>0 and tab[can]['overall']['false_frames']<=.01 and tab[can]['overall']['corner_error']<=tab[base]['overall']['corner_error']+.25)
 route_total=read(NEW/'design.json')['clips'];meta=[]
 for row in route_total:
  d=read(H/'captures/fresh'/row['clip_id']/'complete.json');meta.append(dict(**d,surface=row['surface'],profile=row['profile']))
 # Re-select the strongest measured classical inside every resample, an additional stringent audit.
 choices=[F['chosen'][m] for m in ('raw','photon','four','bmfour')];keys=[k for k,r in tab[can]['individual'].items() if r[0]>0];n=len(keys)
 delta=np.array([[tab[can]['individual'][k][1]/tab[can]['individual'][k][0]-tab[m]['individual'][k][1]/tab[m]['individual'][k][0] for m in choices] for k in keys]);w=np.random.default_rng(3493102).multinomial(n,[1/n]*n,20000)/n
 stringent=dict(best=choices[np.argmin(delta.mean(0))],gain=delta.mean(0).min(),ci=np.quantile((w@delta).min(1),[.025,.975]).tolist())
 write(H/'results.json',dict(methods=tab,registered_pair=comparisons[base],candidate=can,baseline=base,other_comparisons=comparisons,strict_controls=stringent,matched=pairs('fresh'),native=meta,meets_practical_and_statistical_gate=bool(tech),columns=COLS))
if __name__=='__main__':main()
