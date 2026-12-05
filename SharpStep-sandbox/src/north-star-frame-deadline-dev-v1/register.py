from pathlib import Path
import random,json
p=Path(__file__).resolve().parent
o=p.parent/'north-star-collider-scene-dev-v1'
d=json.loads((o/'design.json').read_text())
route=next(r for r in d['clips'] if r['clip_id']=='collider-02')
probes=[119,305,337,365]
orders=[[n,b] for n in probes for b in ['base','lag1','lag2','omit']]
random.Random(441305).shuffle(orders)
for n in probes:
 z=dict(d,clips=[route],duration_s=round(((n+.5)/30+.36)*50+1)/50)
 (p/f'physics-{n}.json').write_text(json.dumps(z,indent=2)+'\n')
(p/'design.json').write_text(json.dumps(dict(route=route,source='north-star-collider-scene-dev-v1',arm='motion_s-photon_s',
    probes=probes,assignments=orders,horizon_s=.300,threshold_native_px=4.,minimum_visible_px=25),indent=2)+'\n')
