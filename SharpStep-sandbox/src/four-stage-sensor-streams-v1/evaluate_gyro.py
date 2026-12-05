"""Held-out secondary sensor estimator; the registered primary rates and routes are reused."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from evaluate import configs
from gyro import PhysicalGyroPredictor, gyro_support, predict_physical_gyro_received
from streams import HERE, TOL, Profile
from train import reference


def route_run(rid):
    centers=(np.arange(150)+.5)/30
    truth=reference(rid,centers)[:,3:]
    pred=PhysicalGyroPredictor(rid)
    rows={}
    def case(mode,cutoff,conf):
        y,ready,_=pred.batch(mode,cutoff,centers,conf)
        err=(y[:,3:]-truth)**2
        return float(np.sqrt(np.mean(np.sum(err,axis=1))))
    for key,conf in configs().items():
        pre=case('B',centers-.020,conf)
        rows[key]={k:{'pre':pre,'post':case(k,centers+.012,conf)} for k in ['B','V']}
    return rid, rows


def audit():
    rng=np.random.default_rng(418009)
    count=0
    for route in (51,60):
        pred=PhysicalGyroPredictor(route)
        for conf in [Profile(),Profile(10,20,10,20,1)]:
            src=pred.source(conf)
            for m in ['A','B','V']:
                for center in rng.uniform(.001,4.99,30):
                    t=center+.012
                    y,meta=pred.predict(m,t,center,conf)
                    cut=meta['ready_s']
                    limited={key:tuple(arr[h<=cut+TOL] for arr in (ts,h,val))
                             for key,(ts,h,val) in src.items()}
                    np.testing.assert_array_equal(y,predict_physical_gyro_received(m,cut,center,limited))
                    count+=1
    return count


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        routes={str(rid):row for rid,row in ex.map(route_run,range(41,61))}
    out=dict(angular_velocity_rmse_by_route=routes, prefix_checks=audit(), mode='Supplementary')
    (HERE/args.output).write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
