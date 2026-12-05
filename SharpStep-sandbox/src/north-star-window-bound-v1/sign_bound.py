"""Descriptive secondary after the main score: restrict a shared plan to the issued sign."""
import itertools
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
report=json.loads((root/'results.json').read_text())
metrics=report['finite']['simultaneous_reference']
masks=[k for k in report['finite']['cohort_common_schedules'] if len(k)==12 and set(k)<={'0','1'}]
branches=('positive','negative','hold')
means=[]
for branch in branches:
    rows=[json.loads(p.read_text()) for p in sorted((root/'scores').glob('confirm-*-'+branch+'.json'))]
    assert len(rows)==12 and all(r['eligible'] for r in rows)
    means.append(np.asarray([[r['finite'][m] for m in masks] for r in rows]).mean(axis=0))
candidates=np.array(list(itertools.product(range(30),repeat=3)))
values=np.stack([means[i][candidates[:,i]] for i in range(3)]).mean(axis=0)
valid=np.all(values[:,1:]>=np.array(metrics[1:])-[.03,.1,.1],axis=1)
ids=np.flatnonzero(valid);i=ids[values[ids,0].argmin()]
s={'descriptive_posthoc':True,'candidates':len(values),'pass_joint_guards':len(ids),'selected':dict(zip(branches,[masks[k] for k in candidates[i]],strict=True)),'metrics':values[i].tolist(),'gain_vs_best_fixed':float(metrics[0]-values[i,0]),'unconstrained_gain':float(metrics[0]-values[:,0].min())}
(root/'sign-bound.json').write_text(json.dumps(s,indent=2)+'\n')
