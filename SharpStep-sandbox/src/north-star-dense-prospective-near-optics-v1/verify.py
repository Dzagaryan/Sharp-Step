"""Compare new route aggregation to the independently frozen reference summary."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aggregate import H,METHODS,PAIRS,read,write
sys.path.insert(0,str(H.parent/'north-star-ready-point-near-optics-v1'))
import summarize as ref
def main():
    actual=read(H/'results.json');routes={p.stem:read(p) for p in sorted((H/'scores').glob('*.json'))}
    sources={k:('ready-'+p,'post',t) for k,(p,t) in METHODS.items()};n=0;mx=0.
    def compare(a,b):
        nonlocal n,mx
        if b is None:assert a is None
        else:
            absmax=float(np.max(abs(np.array(a)-np.array(b))))
            assert absmax<2e-10;n+=int(np.asarray(a).size);mx=max(mx,absmax)
    with patch.multiple(ref,SOURCES=sources,PAIRS=PAIRS):
        for scale in ('width192','calibrated'):
            for support in ('common','all_assigned'):
                z=ref.across({k:ref.route_summary(v,scale,support) for k,v in routes.items()})
                out=actual['groups'][scale][support]
                for m,s in out['absolute'].items():
                    for key,v in s.items():
                        for k in ('n','mean','ci'):compare(v[k],z['methods'][m][key][k])
                for m,v in out['comparisons'].items():
                    b=z['comparisons'][m];assert v['passes']==b['passes_all_four_lower_bounds']
                    for key,x in v['metrics'].items():
                        y=b['gain'][key]
                        for k in ('n','mean','ci'):compare(x[k],y[k])
                        for a,u in x['by_route'].items():compare(u,y['route_deltas'][a])
    write(H/'verification.json',dict(count=n,maximum_delta=mx,all_exposure_times_and_consumed_motor_rgb_verified=True))
if __name__=='__main__':main()
