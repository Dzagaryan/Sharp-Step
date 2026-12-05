from pathlib import Path
import json
from surface import Geometry
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text());source=H.parent/'north-star-half-horizon-marker-dev-v1';old=json.loads((H/'preflight.json').read_text())
rows={}
for c in d['clips'][:2]:
    r=c['clip_id'];row=old['routes'][r];q=row['anchor']['query'];g=Geometry(d,c,source/'cases'/(r+'-hold'))
    a=g.anchor(.5/30,q);rows[r]=dict(anchor=a,lk=row['lk'],affine=row['affine'])
p=any(r['anchor']['qualified'] and all(r[j]['coordinated']==r[j]['delivered']==72 for j in ['lk','affine']) for r in rows.values()) and all(r[j]['p95_ms']<10 for r in rows.values() for j in ('lk','affine'))
(H/'native-gate.json').write_text(json.dumps(dict(passed=bool(p),cases=rows),indent=2)+'\n');print(p)
