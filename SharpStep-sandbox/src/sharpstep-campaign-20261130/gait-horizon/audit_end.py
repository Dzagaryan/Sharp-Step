"""Recompute all held-out external and contact-specialist losses from saved, common-endpoint paths."""
from pathlib import Path
import numpy as np
from data import H,write
from engine import names
from summarize import read,stat
def check(path,t,p,target):
    assert p.shape==t.shape[:2] and (p[:,[0,-1]]==t.shape[-1]//2).all() and (np.abs(np.diff(p,axis=1))<=1).all()
    q=np.take_along_axis(t,p[:,:,None],axis=2)[:,:,0]
    x=np.column_stack([np.sort(q,axis=1)[:,-2:].mean(1),q.mean(1),q.max(1)]).mean(0)
    np.testing.assert_allclose(x,target,atol=1e-8)
    return len(q)
def audit():
    source=read(H/'causal-event/results.json');out={};total=0;counts={}
    for n in names('GT','holdout'):
        with np.load(H/'evaluation'/(n+'-traces.npz')) as data,np.load(H/'causal-event'/(n+'-paths.npz')) as heads:
            for k in heads.files:total+=check(n,data['target'],heads[k],source[n]['mean'][k])
    counts['gt_six_frame_schedules_verified']=total
    for clock in ('rolling','precommit'):
        for baseline in ('A','stale','pll','base'):
            out['B~'+baseline+'_'+clock]=stat([r['mean'][baseline+'_'+clock][0]-r['mean']['B_'+clock][0] for r in source.values()])
    tr=read(H/'true-event/results.json');out['true_event~base']=stat([v['base'][0]-v['true_event'][0] for v in tr.values()])
    out['midway~base']=stat([v['base'][0]-v['midway'][0] for v in tr.values()])
    out['near_minus_far']=stat([v['within_slot']['closer_minus_farther_deg'] for v in tr.values()])
    for a in ('A','B','pll','stale'):out['relative_teacher_mse_'+a]=stat([q['relative_teacher_mse'][a] for q in source.values()])
    out['pll_coverage']=float(np.mean([r['pll_forecast_coverage'] for r in source.values()]))
    for n in ('EIL_Mask2','EIL_Stairs'):
        if not (H/'jeplo-transfer'/(n+'.json')).exists():continue
        total=0
        with np.load(H/'jeplo-transfer'/(n+'-paths.npz')) as z:
            report=read(H/'jeplo-transfer'/(n+'.json'))
            for k in report['metrics']:total+=check(n,z['cost'],z[k],report['metrics'][k])
        counts[n]=total
    write(H/'causal-event/paired.json',out);write(H/'end-audit.json',counts)
if __name__=='__main__':audit()
