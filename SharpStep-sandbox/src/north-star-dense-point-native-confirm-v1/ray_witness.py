"""Сравнивает оценённую 3D-точку с двумя непосредственно записанными PhysX raycast."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    d=read(H/'design.json');rows={}
    for name,arm in d['assignments']:
        k=name+'-'+arm;case=H/'cases'/k
        s=read(H/'scores'/(k+'.json'));w=read(case/'assigned-ray-witness.json');r=s['anchor']
        record=dict(assigned=w['assigned'],qualified=s['initial_qualified'],geometry_ids_match=False)
        if w['assigned']:
            record['geometry_ids_match']=bool(w['optical_material']==r['material'])
            record['native_xy_equals_received_rgb_query']=bool(w['xy']==r['query'])
            record['initial_3D']=r.get('exact_xyz')
            for tag in ('local','ray'):
                hit=w.get(tag,{})
                record[tag]=dict(path=hit.get('path'),hit=bool(hit.get('hit')),distance_from_query_m=None if r.get('exact_xyz') is None or not hit.get('hit') else float(np.linalg.norm(np.array(hit['hit_xyz'])-r['exact_xyz'])))
        rows[k]=record
    return rows
if __name__=='__main__':
    import sys
    v=main();p=H/'physx-ray.json'
    if '--check' in sys.argv:assert read(p)==v
    else:p.write_text(json.dumps(v,indent=2)+'\n')
