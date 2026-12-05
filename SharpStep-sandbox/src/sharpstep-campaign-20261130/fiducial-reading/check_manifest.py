"""Reconcile assignments, native receipts, camera byte payload, marker geometry and eligibility."""
from collections import Counter
import itertools,cv2,numpy as np
from paths import H,NEW,read,digest,write
from render_tags import specs
def main():
 rows=specs('fresh');dev=specs('dev');assert len(rows)==30 and len(set(r['seed'] for r in rows))==30
 assert not ({r['seed'] for r in rows}&{r['seed'] for r in dev})
 assert not ({r['scene_seed'] for r in rows}&{r['scene_seed'] for r in dev})
 D={};ids={};over=[];sides=[];targets=[];native=Counter();rg=Counter();perworld={};sources=[]
 for phase in ['dev','fresh']:
  ids[phase]=set()
  for spec in (dev if phase=='dev' else rows):
   k=spec['clip_id'];d=H/'captures'/phase/k;status=read(d/'complete.json')
   if phase=='fresh':
    src=read(NEW/'outcomes'/(k+'.json'));assert digest(NEW/'motion'/(k+'.npz'))==src['motion_sha256'];native[src['status']]+=1
   if not status['available']:continue
   with np.load(d/'observations.npz') as z:
    assert all(z[x].shape==(8,216,384,3) and z[x].dtype==np.uint8 for x in ('sharp','raw50','raw200'))
    assert np.allclose(z['centers'],(np.arange(38,46)+.5)/30.) and np.any(z['raw50']!=z['raw200'])
   gt=read(d/'truth.json');assert len(gt)==8
   ids[phase].update(x['id'] for x in gt[0] if x['id']>=0 and not x['absent'])
   if phase=='dev':continue
   rg[spec['surface']+'/'+spec['profile']]+=1
   perworld[k]=dict(negative=status['negative'],empty=all(x['absent'] for x in gt[0]),eligible=sum(m['eligible'] for f in gt for m in f))
   for j,marks in enumerate(gt):
    for m in marks:
     if m['eligible']:sides.append(m['side_px']);targets.append(m['center_depth_m'])
    polys=[]
    for m in marks:
     if m['absent']:continue
     xy=np.asarray(m['corner'],'f4');polys.append(np.ascontiguousarray((xy-xy.mean(0))*1.25+xy.mean(0)))
    for a,b in itertools.combinations(polys,2):
     v=cv2.intersectConvexConvex(a,b)[0]
     if v>1e-3:over.append((k,j,float(v)))
 assert not ids['dev']&ids['fresh']
 write(H/'manifest-audit.json',dict(assigned=len(rows),native=dict(native),assignment_groups=dict(rg),observed=perworld,distinct_positive_ids={p:len(v) for p,v in ids.items()},id_ranges={p:[min(v),max(v)] for p,v in ids.items()},between_parts_common_ids=0,overlapping_quiet_zones=over,observed_side_px=np.quantile(sides,[0,.5,1]).tolist(),observed_depth_m=np.quantile(targets,[0,.5,1]).tolist()))
if __name__=='__main__':main()
