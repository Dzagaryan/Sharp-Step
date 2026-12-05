from pathlib import Path
import subprocess
from shared import HERE,RUNS,MASKS,COLS,read,save,features
from infer import evaluate,summarize,skill
import numpy as np

if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','model.sha256'],check=True,cwd=HERE)
    model=read(HERE/'model.json'); assert model['masks']==MASKS
    rows=[]
    for src in sorted((RUNS/'north-star-window-bound-v1'/'scores').glob('*.json')):
        d=read(src);name=d['case'];group=name.rsplit('-',1)[0]
        cap=features(RUNS/'north-star-preview-confirm-v1'/'cases'/name/'physics/trajectory.npz',36.5/30)
        data=dict(case=name,group=group,features=cap,eligible=d['eligible'],finite=d['finite'],reference=d['reference'])
        r=evaluate(model['params'],data)
        previous=read(RUNS/'north-star-window-policy-v1'/'scores'/(name+'.json'))['windows']['36']
        assert previous['eligible']==d['eligible']
        for k in ('S_photon','C_active_photon','GS8_motion_photon'):
            existing=previous['arms'][k];r['outcomes'][k]=[existing[x] for x in COLS]
        rows.append(r)
    assert len(rows)==36
    for group in {r['group'] for r in rows}:
        siblings=[r for r in rows if r['group']==group]
        assert len({r['chosen']['adaptive'] for r in siblings})==1 and len({tuple(r['features']['vector']) for r in siblings})==1
    save(HERE/'transfer-results.json',dict(summary=summarize(rows),prediction=skill(rows),cases=rows))
