"""Reassign observed frame detections to the alternate measured image completion phase."""
import json
import numpy as np
from design import D,dump
def run():
    spec=json.loads((D/'dev/design.json').read_text());phase=json.loads((D/'phases.json').read_text())
    rows=[]
    for c in spec['clips']:
        for m in ['mhc','tiny','tiny-matched']:
            log=json.loads((D/'dev/runs'/c['clip_id']/m/'vision/audit.json').read_text())
            im=log['images'];cens=np.asarray([h['center'] for h in im]);present=np.asarray([h['ok'] for h in im]);ticks=np.asarray([v['t'] for v in log['writes']])
            ops=['mhc','reg5edge']
            assignments=[]
            for b in ops:
                lag=.01265+phase[b]['isp_detector_ms'][1]*.001
                fresh=[];last=[]
                for t in ticks:
                    ids=np.flatnonzero((cens+lag<=t+1e-10)&(cens>=t-.32)&present)
                    last.append(int(ids[-1]) if len(ids) else -1)
                for i,st in enumerate(cens):
                    use=ticks[np.array(last)==i]
                    fresh.append(bool(len(use) and use[0]-st<=1/30+1e-10))
                assignments.append((np.array(last),fresh))
            actual=np.array([v['frame'] for v in log['writes']])
            primary_idx=1 if m=='tiny' else 0
            assert np.array_equal(actual,assignments[primary_idx][0])
            rows.append(dict(case=c['clip_id'],arm=m,discordant_motor_ticks=int(np.sum(assignments[0][0]!=assignments[1][0])),ticks=len(ticks),
                             timely_if_mhc_slot=sum(assignments[0][1]),timely_if_tiny_slot=sum(assignments[1][1]),frames=len(im)))
    dump(D/'dev/phase-reassignment.json',rows)
if __name__=='__main__':run()
