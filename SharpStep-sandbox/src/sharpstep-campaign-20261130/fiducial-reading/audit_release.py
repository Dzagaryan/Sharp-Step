"""Cross-check all archived test assignments, disjoint IDs/seeds, messages and per-route payloads."""
from paths import H,NEW,B,read,write,digest
from collections import Counter
import numpy as np
def main():
 allseeds=set();allids=set();methods={};unique=0
 for ph,design,top in [('fresh',NEW/'design.json',NEW),('deadline',H/'deadline-design.json',B/'restoration-confirm'),('third',H/'third-design.json',B/'restoration-confirm'),('geometry',H/'geometry-design.json',B/'restoration-confirm'),('zone',H/'zone-design.json',B/'fast-confirm')]:
  clips=read(design)['clips'];assert len(clips)==30;newseeds={s['seed'] for s in clips};assert len(newseeds)==30 and not allseeds&newseeds;allseeds|=newseeds
  ids=set();counts=Counter()
  for s in clips:
   k=s['clip_id'];d=H/'captures'/ph/k;r=read(d/'complete.json');src=read(top/'outcomes'/(k+'.json'));counts[src['status']]+=1
   assert digest(top/'motion'/(k+'.npz'))==src['motion_sha256'];assert r['available'] and set(r['frames'])==set(range(38,46))
   gt=read(d/'truth.json');ids.update(x['id'] for x in gt[0] if x['id']>=0 and not x['absent'])
   with np.load(d/'observations.npz')as z:assert all(z[x].shape==(8,216,384,3) for x in ['sharp','raw50','raw200'])
   if ph not in ['fresh','zone']:
    f={'deadline':'deadline','third':'third','geometry':'geometry'}[ph];res=read(H/(f+'-receipts')/(k+'.json'))
    assert res['available'] and all(len(v['rows'])==8 for v in res['arms'].values())
  assert not allids&ids;allids|=ids;methods[ph]=dict(worlds=len(clips),native=dict(counts),unique_ids=len(ids))
 zr=read(H/'zone-host-raw.json');issuance=read(H/'issuance.json');assert len(zr['records'])==120
 assert len({x for v in issuance['issued'].values() for x in v})==144 and all(len(v)==48 for v in issuance['issued'].values())
 for nm,fn in zr['receivers'].items():
  rows=[__import__('json').loads(line) for line in (H/fn).read_text().splitlines()]
  if nm=='zone':assert all(row['id'] in issuance['issued'][issuance['station_zone'][row['station']]] for row in rows)
  assert all(len(r['events'])==8 for r in zr['records'])
 for fn in ['inventory-results','inventory-strict','inventory-two']:
  i=read(H/(fn+'.json'));rr=(H/i['ledger']).read_text().splitlines();assert len(rr)==i['inventory_actions'] and len(i['rows'])==i['reports'];assert sum(s['timely_apply'] for s in i['rows'])==i['applied_in_time']
 for nm,counts in [('background',60),('foils-events',30),('matched-receipts',30),('loss-map-worlds',30)]:assert len(list((H/nm).glob('*.json')))==counts
 o=read(H/'loss-map.json')
 for m,r in o.items():
  t=r['totals'];assert sum(t.get(k,0) for k in ['useful','corner_gate','existing_quad_unread','no_quad_soft4_readable','no_quad_soft4_unread'])==t['eligible']
 write(H/'release-audit.json',dict(confirmation=methods,unique_confirmatory_native_worlds=len(allseeds),unique_positive_ids_across_five_confirmations=len(allids),inventory_receipts_match=True,loss_partition_reconciles=True))
if __name__=='__main__':main()
