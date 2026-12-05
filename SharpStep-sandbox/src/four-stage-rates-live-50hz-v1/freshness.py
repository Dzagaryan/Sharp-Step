"""Observed packet epochs at raw-ready and the number of frames already complete without a barrier."""
from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text())
cols=('imu','enc','contact');results={}
for arm in ('B-mid','V-mid'):
    rows=[]
    for r,a in d['assignments']:
        if a!=arm:continue
        case=H/'cases'/f'{r}-{a}'
        with np.load(case/'wall-clock.npz') as w:epoch=float(w['epoch'])
        events=json.loads((case/'events.json').read_text())
        for i in d['primary_frame_ids']:
            e=events['frames'][i];end=e['last_row_end_s'];latest=e['post_packets']
            fresh=all(c in latest and latest[c][0]>=end-1e-9 for c in cols)
            arrived=all(c in latest and latest[c][0]>=end-1e-9 and latest[c][1]<=e['raw_host']-epoch+1.e-9 for c in cols)
            if arm=='B-mid':assert fresh==arrived
            first=np.ceil(end*50-1e-9)/50
            # At 50Hz, if the logged newest packet is the very first eligible one,
            # recorded arrival gives the exact fresh-all event time on this frame.
            exact=all(c in latest and abs(latest[c][0]-first)<1e-8 for c in cols)
            wait_need=max(0.,1000*(max(latest[c][1] for c in cols)-(e['raw_host']-epoch))) if exact else None
            rows.append(dict(route=r,frame=i,latest_fresh_at_cut=bool(fresh),latest_fresh_at_raw=bool(arrived),first_packet_exact=bool(exact),required_wait_exact_ms=wait_need,raw_after_last_row_ms=(e['raw_host']-epoch-end)*1000,
                physical_next_packet_after_last_row_ms=(first-end)*1000,actual_wait_ms=(e['post_cut_host']-e['raw_host'])*1000,timed_out=e['timeout']))
    vals=lambda key:np.array([v[key] for v in rows])
    agg={k:int(vals(k).sum()) for k in ['latest_fresh_at_cut','latest_fresh_at_raw','first_packet_exact','timed_out']}
    for name in ('actual_wait_ms','raw_after_last_row_ms','physical_next_packet_after_last_row_ms'):
        agg[name]=dict(median=float(np.median(vals(name))),p95=float(np.quantile(vals(name),.95,method='inverted_cdf')))
    results[arm]=dict(assigned=len(rows),aggregate=agg,events=rows)
(H/'freshness.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
