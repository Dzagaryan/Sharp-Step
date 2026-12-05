from route import *
sys.path.insert(0,str(HERE.parent/'go2-motor-search'))
from aggregate import intervals
def main():
 o={}
 for split in ('val','test'):
  ws=windows(split);c={r['j']:r for r in read(ROUTE/'replay'/split/'clock.json')};b=np.array([w['block'] for w in ws]);r={}
  for h in (20,50):
   dif=[];tim=[];nref=[]
   for w in ws:
    j=w['j'];cap=(w['t'][3 if h==20 else 4]-w['clock'])*1000;s=c[j];tim.append(s['sink_vs_nominal']<=cap)
    with np.load(ROUTE/'replay'/split/f'{j}.npz') as raw,np.load((OUT if split=='test' else HERE)/'records'/split/f'{j}.npz') as z:
     ids=z['ids'+str(h)];y=z['obs'+str(h)];nref.append(len(ids));dif.append(np.mean(err(raw[f'{h}_ordinary'][ids],y)-err(raw[f'{h}_routed'][ids],y)) if len(y) else np.nan)
   dif=np.array(dif);ok=np.array(tim);zero=dif.copy();zero[~ok&np.isfinite(dif)]=0
   r[h]=dict(ontime_with_ref=int((ok&np.isfinite(dif)).sum()),late_with_ref=int((~ok&np.isfinite(dif)).sum()),late_points=int(np.array(nref)[~ok].sum()),paired_gain_before_deadline=intervals(dif[ok],b[ok]),equal_fallback_for_late=intervals(zero,b))
  o[split]=r
 write(ROUTE/'deadline.json',o)
if __name__=='__main__':main()
