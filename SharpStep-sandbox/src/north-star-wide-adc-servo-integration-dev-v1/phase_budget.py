"""Forward calculation on the untouched first instrument, before alternative native phase capture."""
import json, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent;D=json.loads((R/'design.json').read_text())
def read(p):return json.loads(p.read_text())
def q(v):return float(np.quantile(v,.95,method='higher'))
def run(r,a,ph):
    p=R/'cases'/f'{r}-{a}';ev=read(p/'events.json');f=ev['frames'][:60];acts=ev['acts']
    cohort=np.array([x['poll_host'] for x in acts]);receipt=np.array([x['applied_host'] for x in acts])
    with np.load(p/'wall-clock.npz') as z:t=z['time_s'];host=z['host_s'];epoch=z['epoch']
    co,ow=[],[];op=[]
    for x in f:
        c=x['center_s'];ec=c+ph;idx=x['frame'];new_charged=np.ceil((ec+x['exposure_ms']/2000)*200-1e-9)/200
        available=np.interp(new_charged,t,host)+(x['ready_host']-np.interp(x['closed_native_s'],t,host))
        k=np.searchsorted(cohort,max(available,float(epoch+c)))
        co.append(1000*(receipt[k]-(epoch+c)));ow.append(1000*(receipt[k]-np.interp(ec,t,host)));op.append(1000*(cohort[k]-available))
    return dict(common=q(co),own=q(ow),min_slack=min(op))
if __name__=='__main__':
    # Only the preexisting parent hypothesis of -7.5 ms and the native zero are queried.
    res={s['clip_id']:{a:{str(ph):run(s['clip_id'],a,ph) for ph in (0.,-.0075)} for a in ('S8','C8')} for s in D['clips']}
    (R/'phase-budget.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
