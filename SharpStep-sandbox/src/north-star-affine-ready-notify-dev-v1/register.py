"""Стратифицированный порядок прохождения одного полного блока на физический повтор."""
import json, random
from pathlib import Path
H=Path(__file__).resolve().parent
prior=H.parent/'north-star-affine-native-point-dev-v1'
d=json.loads((prior/'design.json').read_text())
arms=[w+'-'+v for w in ('poll','ready') for v in ('lk','affine')]
draw=random.Random(69546731); runs=[]
for rep in (False,True):
    block=[[c['clip_id'],a] for c in d['clips'] if c['repeat']==rep for a in arms]
    draw.shuffle(block);runs.extend(block)
d.update(arms=arms,assignments=runs,order_seed=69546731,primary_split='fixed-point-new',primary_frames=60)
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
