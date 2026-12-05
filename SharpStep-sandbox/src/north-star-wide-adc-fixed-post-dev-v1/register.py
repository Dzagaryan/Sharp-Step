from pathlib import Path
import json,random
R=Path(__file__).resolve().parent
d=json.loads((R.parent/'north-star-wide-adc-phase-live-dev-v1/design.json').read_text())
rng=random.Random(675201)
blocks=[(s['clip_id'],a) for s in d['clips'] for a in ('S','C')];rng.shuffle(blocks);order=[]
for idx,(r,a) in enumerate(blocks):
    builds=['ref','opt'] if idx%2==0 else ['opt','ref']
    order += [[r,'red',a+'-'+b+'0'] for b in builds]
d.update(arms=['S-ref0','S-opt0','C-ref0','C-opt0'],assignments=order,pilot=[],main_order=order,measured_clock='no optical phase shift',stages=['same as live zero', 'omit unused fixed shutter noise estimate and split the exact Wiener into six contiguous output row ranges using existing shot workers'])
(R/'design.json').write_text(json.dumps(d,indent=2)+'\n')
