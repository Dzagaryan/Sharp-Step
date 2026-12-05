"""Optional post-exposure-packet wait from recorded native physics times."""
import json
import numpy as np
from gs_predict import HERE, PACKAGE


def summarize(v):return {k:float(x) for k,x in zip(('mean_ms','p05_ms','p95_ms'),(np.mean(v),np.percentile(v,5),np.percentile(v,95)))}

if __name__=='__main__':
    rows={}
    for shutter in (5,20):
        for phase in (0,10):
            end=np.arange(9,145)/30+(phase+shutter)/1000
            waits={};ages={}
            for clip in range(41,51):
                with np.load(PACKAGE/'motion'/f'{clip}.npz') as z:
                    time=z['time_s'];target=z['joint_target_available_s']
                for field,(measured,arrived) in {'imu':(time[::20],time[::20]+.020),'contact':(time[::2],time[::2]+.005),'encoders':(time[::4],time[::4]+.020),'issued_target':(target,target)}.items():
                    fp=np.searchsorted(measured,end-1e-12);last=np.searchsorted(arrived,end+1e-12,side='right')-1
                    waits.setdefault(field,[]).extend(1000*(arrived[fp]-end));ages.setdefault(field,[]).extend(1000*(end-measured[last]))
            rows[f'{shutter}ms/{phase}ms']=dict(optional_wait_until_measurement_dated_at_or_after_end={k:summarize(x) for k,x in waits.items()},
                                                latest_available_sample_age_at_end={k:summarize(x) for k,x in ages.items()})
    (HERE/'packet-phase.json').write_text(json.dumps(rows,indent=2)+'\n')
