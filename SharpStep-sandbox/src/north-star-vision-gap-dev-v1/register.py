"""Назначения по архивной геометрии, без моторных и зрительных исходов."""
import json, random, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-collider-scene-dev-v1'
sys.path.insert(0,str(SRC))
import scene_v2
from render import Renderer
scene_v2.install_renderer()
d=json.loads((SRC/'design.json').read_text())
routes={r['clip_id']:r for r in d['clips']}
probes={'119':'collider-02','305':'collider-02'}
arm='motion_s-photon_s'
selection={}
for rt in ('collider-03','collider-01'):
    p=SRC/'cases'/f'{rt}-{arm}'/'vision/frames.npz'
    v=Renderer.from_pose(np.array([0.,0.,.4]),np.eye(3),routes[rt]['scene_seed'],True)
    with np.load(p) as a:
        areas=[]
        for i in range(294,312):
            v.paint(a['origin'][i],a['rotation'][i])
            areas.append(int((v.ids==3).sum()))
    selection[rt]=areas
    if min(areas)>=25:
        probes['294']=rt
        break
arms=['gap0','gap1','gap2','gap4','gap8','gap4lag1','gap4lag2','gap4omit']
jobs=[[int(p),a] for p in probes for a in arms]
random.Random(64902831).shuffle(jobs)
out=dict(source=SRC.name,arm=arm,probes=probes,selection_area=selection,arms=arms,assignments=jobs)
(ROOT/'design.json').write_text(json.dumps(out,indent=2)+'\n')
for p,rt in probes.items():
    for k,seconds in [('full',d['duration_s']),('fork',np.ceil((float(p)/30+.72)*50)/50)]:
        (ROOT/f'physics-{p}-{k}.json').write_text(json.dumps(dict(d,clips=[routes[rt]],duration_s=float(seconds)),indent=2)+'\n')
