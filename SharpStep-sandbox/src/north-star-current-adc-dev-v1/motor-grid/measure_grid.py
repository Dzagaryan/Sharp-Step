import csv
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
LIVE=HERE.parents[1]/'north-star-adc14-native-dev-v1'


def read(path):
    return json.loads(path.read_text())


def p95(xs):
    return float(np.quantile(xs,.95,method='inverted_cdf'))


def main():
    rows=[];summary={}
    design=read(LIVE/'design.json')
    for route,branch,arm,cue in design['order']:
        case=LIVE/'cases'/'-'.join([route,branch,arm,cue])
        epoch=read(case/'wall-clock.json')['epoch_monotonic_s']
        capture=read(case/'vision/camera.json')['frames']
        with np.load(case/'actual-actions.npz') as a:
            motors=a['applied_s'];host=a['applied_host_monotonic_s']
        assert len(capture)==102 and np.all(np.diff(motors)>0) and np.all(np.diff(host)>0)
        for i,f in enumerate(capture):
            center=(i+.5)/design['fps']
            idx=int(np.searchsorted(motors,f['close_s']-1e-9))
            floor=1000*(host[idx]-(epoch+center))
            age=1000*(f['ack_wall_s']-(epoch+center))
            assert f['frame_id']==i and f['ack_native_s']>=motors[idx]-1e-9 and age>=floor-1e-5
            rows.append(dict(route=route,arm=arm,cue=cue,frame=i,actual=age,optimistic=floor,
                             ideal_native_ms=1000*(motors[idx]-center),shutter=f['exposure_ms']))
    for arm in ('F8','L'):
        for cue in ('stop','go'):
            group=[r for r in rows if r['arm']==arm and r['cue']==cue]
            actual=p95([r['actual'] for r in group]);floor=p95([r['optimistic'] for r in group])
            assert abs(actual-read(LIVE/'results.json')['groups'][cue+'/'+arm]['common_nominal_p95'])<1e-5
            threshold=actual-5
            summary[f'{arm}/{cue}']=dict(actual_ms=actual,floor_ms=floor,gain_max_ms=actual-floor,
                nominal_native_p95_ms=p95([r['ideal_native_ms'] for r in group]),
                actual_frames_inside_minus5=sum(r['actual']<=threshold for r in group),
                possible_frames_inside_minus5=int(sum(r['optimistic']<=threshold for r in group)),needed=math.ceil(.95*len(group)))
    phase={}
    for offset in (-6.,-7.,-7.5,-8.,-10.):
        centers=(np.arange(102)+.5)/30
        close=centers+(offset+4)/1000
        ticks=np.ceil(close*50-1e-9)/50
        phase[str(offset)]=p95((ticks-centers)*1000)
    with (HERE/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (HERE/'results.json').write_text(json.dumps(dict(groups=summary,ideal_GS8_phase=phase),indent=2)+'\n')
    return summary,phase


if __name__=='__main__':
    print(main())
