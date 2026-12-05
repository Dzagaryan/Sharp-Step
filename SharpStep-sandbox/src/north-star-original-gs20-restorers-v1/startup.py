"""Check whether the shared cold-start mask executes a different sensor-only policy on these routes."""
from pathlib import Path
import json
import numpy as np
from clocks import HERE,streams,ALLOWED

def main():
    rows={};corpus=HERE.parent/'go2-gs-corpus-v1'
    for i in range(41,61):
        key=str(i);pack={}
        with np.load(corpus/'motion'/(key+'.npz')) as z:
            for k in ALLOWED:
                v=z[k];pack[k]=v[None] if v.ndim>=2 else v
        close=pack['reference_s']+.010
        h={'imu':.2,'stance':.12,'joint':.12,'cmd':.2,'target':.12}
        first={k:np.float64(v[0][0])+h[k] for k,v in streams(pack,0,'nominal').items()}
        sensor=max(first[k] for k in ('imu','joint','stance'));allv=max(first.values())
        a=close>=sensor-1.e-12;b=close>=allv-1.e-12
        rows[key]=dict(sensor_before_s=float(sensor),all_before_s=float(allv),different=int(np.sum(a!=b)),first_use=int(np.flatnonzero(b)[0]))
    assert all(v['different']==0 for v in rows.values())
    (HERE/'startup.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
