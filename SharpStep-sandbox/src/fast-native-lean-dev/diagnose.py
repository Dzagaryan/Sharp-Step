"""Read incurred timing debt from the actual simulation callbacks on the qualification stream."""
import json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
ref=BASE.parent/"north-star-fast-native-clock-dev-v1"
def load(p):return json.loads(p.read_text())
def intervals(mask):
    starts=np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
    ends=np.flatnonzero(mask & ~np.r_[mask[1:],False])
    return zip(starts,ends,strict=True)
o={}
for hz in (1000,500):
    res=[]
    for arm in ("Sx","Px","R2x"):
        name=f"acquisition-confirm-01-left-{arm}-stop"
        folder=BASE/str(hz)/"cases"/name
        with np.load(folder/"wall-clock.npz") as w:
            t=w["native_time_s"];host=w["observed_host_monotonic_s"]
        epoch=load(folder/"wall-clock.json")["epoch_monotonic_s"]
        debt=(host-epoch-t)*1000
        over=debt>10
        heavy=[dict(first_s=float(t[a]),last_s=float(t[b]),ticks=int(b-a+1),peak_ms=float(np.max(debt[a:b+1])))
               for a,b in intervals(over)]
        worst=np.argsort(np.diff(host))[-5:][::-1]
        res.append(dict(arm=arm,ticks=len(t),ticks_over_10ms=int(over.sum()),segments=heavy,
            min_mean_savings_us_per_physical_step_for_20ms_terminal_debt=max(0.,float(debt[-1])-20)*1000/(len(t)-1),
            largest_observed_gaps=[dict(end_native_s=float(t[i+1]),host_gap_ms=float((host[i+1]-host[i])*1000)) for i in worst]))
    o[str(hz)]=res
(BASE/"debt-diagnosis.json").write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")
