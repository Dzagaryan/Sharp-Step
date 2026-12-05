from pathlib import Path
import json,random,itertools,copy
R=Path(__file__).resolve().parent;orig=json.loads((R.parent/'north-star-wide-adc-servo-integration-dev-v1/design.json').read_text())
d=copy.deepcopy(orig);d['clips']=[copy.deepcopy(orig['clips'][0]),copy.deepcopy(orig['clips'][1])]
for s,k in zip(d['clips'],[25,28]):
    s['cue_frame']=k;s['cue_s']=.85 if k==25 else .945
d['arms']=['S0','S7','C0','C7','L0','L7']
levels=['red','green']
d['materials']={'before':[230,140,30],'red':[225,35,35],'green':[35,225,35]}
d['phases_s']={'0':0.,'7':-.0075}
d['pilot']=[['anticipate-01','red','S0'],['anticipate-01','red','S7']]
allrows=[list(row) for row in itertools.product([s['clip_id'] for s in d['clips']],levels,d['arms'])]
left=[row for row in allrows if row not in d['pilot']];random.Random(150742289).shuffle(left);d['main_order']=left;d['assignments']=d['pilot']+left
d['event_motor']={'red':-.30,'green':.30,'duration_applied_ticks':2,'latch':'first real RGB event direction on each route'}
d['analysis']='two optical clocks; common nominal c and actual c+phase; all assigned primary frame and action endpoints'
(R/'design.json').write_text(json.dumps(d,indent=2)+'\n')
