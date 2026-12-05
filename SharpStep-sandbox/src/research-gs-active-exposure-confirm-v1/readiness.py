"""Prespecified secondary aperture-close times, from actual selected shutter per frame."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
reg=json.loads((here/'design.json').read_text())['clips']
data=[json.loads((here/'clips'/f"{r['clip_id']}.json").read_text()) for r in reg]
out={}
for light in (100,1000,10000):
    times={p:[] for p in ('fixed','sensors','sensors_body')}
    for c in data:
        for w in c['windows_by_light']:
            if w['light']==light:
                for name in times:
                    times[name].extend(ms/2 for ms in w['shutters_ms'][name][2:])
    assert all(len(x)==2160 for x in times.values())
    moments={p:{'mean':float(np.mean(x)),'p95':float(np.percentile(x,95))} for p,x in times.items()}
    out[light]={'ready_after_planned_center_ms':moments,'mean_advance_of_pre_command_ms':moments['sensors']['mean']-moments['sensors_body']['mean'],
                'p95_advance_of_pre_command_ms':moments['sensors']['p95']-moments['sensors_body']['p95']}
dest=here/'readiness.json'
dest.write_text(json.dumps({'scope':'Aperture-close only, computed from applied GS exposure per frame. Zero readout; transport, compute and action tick excluded.', 'by_light':out},indent=2)+'\n')
print([(l,round(v['mean_advance_of_pre_command_ms'],3),v['p95_advance_of_pre_command_ms']) for l,v in out.items()])
