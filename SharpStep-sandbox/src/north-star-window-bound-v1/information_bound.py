"""Same finite masks and global guards, restricted only by the information that is shared."""
import json
from pathlib import Path

import numpy as np

from bound import COLS, masks, optimize, write_json

root=Path(__file__).resolve().parent
rows=[json.loads(p.read_text()) for p in sorted((root/'scores').glob('confirm-*.json'))]
assert len(rows)==36 and all(r['eligible'] for r in rows)
main=json.loads((root/'results.json').read_text())['finite']
target={'all_four': np.array(main['simultaneous_reference'])}
functions={
    'single_schedule':lambda r:'all',
    'known_yaw_sign':lambda r:r['case'].split('-')[-1],
    'known_route_no_sign':lambda r:r['case'].rsplit('-',1)[0],
    'known_route_and_fork':lambda r:r['case'],
}
reports={}
for source,key in functions.items():
    groups=sorted({key(r) for r in rows})
    opts=masks()
    group_arrays=[np.mean([[r['finite'][mask] for mask in opts] for r in rows if key(r)==g],axis=0) for g in groups]
    q=optimize(group_arrays,target)
    for sol in (q['unguarded'],q['guarded']['all_four']):
        sol['mask_by_group']=dict(zip(groups,[opts[j] for j in sol.pop('indices')],strict=True))
        sol['gain_vs_best_fixed']=float(target['all_four'][0]-sol['metrics'][0])
    reports[source]=q
write_json(root/'information-value.json',dict(descriptive_secondary=True,columns=COLS,reference=target['all_four'],groups=reports))
