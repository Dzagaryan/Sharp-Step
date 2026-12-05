"""Secondary B/V comparison on world anchors jointly visible in B and V."""
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
import evaluate
from repeat import invalid
from scipy.stats import t
d=json.loads((H/'design.json').read_text())
evaluate.H=H;evaluate.D=d
arms=['B-slowall','V-slowall'];out=[]
for r in d['clips']:
    route=r['clip_id']
    if not all((H/'cases'/f'{route}-{a}'/'finished.txt').is_file() for a in arms):continue
    b,b_desc=evaluate.load_one(route,arms[0]);v,v_desc=evaluate.load_one(route,arms[1])
    windows=[]
    for w in evaluate.WINDOWS:
        x,tags=evaluate.track.landmarks(b,w)
        bt=evaluate.track.track(b,w,x,tags);vt=evaluate.track.track(v,w,x,tags)
        common=bt['eligible']&vt['eligible']
        diff={}
        if common.any():
            diff=dict(epe=float((bt['errors']['post'][common]-vt['errors']['post'][common]).mean()),retention_pp=100*float(bt['alive']['post'][common].mean()-vt['alive']['post'][common].mean()))
        windows.append(dict(frame=int(w),initial=len(x),common=int(common.sum()),**diff))
    def delta(x,y):return None if x is None or y is None else float(x-y)
    means=lambda k:None if not any(k in w for w in windows) else np.mean([w[k] for w in windows if k in w])
    bt=b_desc['timing'];vt=v_desc['timing']
    bp=b_desc['photo']['post'];vp=v_desc['photo']['post']
    out.append(dict(route=route,phase=r['phase'],eligible=all(not invalid(H/'cases'/f'{route}-{a}') for a in arms),windows=windows,ready_gain=delta(vt['ready_p95'],bt['ready_p95']),motor_gain=delta(vt['motor_p95'],bt['motor_p95']),psnr=delta(bp['scene_full'],vp['scene_full']),psnr_crop=delta(bp['scene_crop8'],vp['scene_crop8']),epe=means('epe'),retention_pp=means('retention_pp')))
def ci(xs):
    n=len(xs)
    if n<2 or any(x is None for x in xs):return [None,None,None]
    a=np.mean(xs);m=t.ppf(.975,n-1)*np.std(xs,ddof=1)/np.sqrt(n)
    return [a,a-m,a+m]
stats={}
for ph in (0,1,'all'):
    sel=[r for r in out if ph=='all' or r['phase']==ph]
    stats[str(ph)]={k:ci([r[k] for r in sel]) for k in ('ready_gain','motor_gain','psnr','psnr_crop','epe','retention_pp')}
(H/'secondary-bv.json').write_text(json.dumps(dict(routes=out,phases=stats),indent=2,allow_nan=False)+'\n')
print(len(out))
