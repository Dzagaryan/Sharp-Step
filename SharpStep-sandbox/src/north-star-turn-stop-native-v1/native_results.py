"""Summarize true triplet-matched timings and physical maximum forward overshoot only."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t as student

ROOT=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def describe(a):
    v=np.asarray(a,dtype=float)
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),sd=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()),values=v.tolist())
def main():
    data=load(ROOT/'native-qa.json');design=load(ROOT/'design.json')
    desc={};contrasts={}
    all_rows=[x for branches in data.values() for settings in branches.values() for x in settings.values()]
    for a in ('C','S2','S8'):
        rows=[r for r in all_rows if r['arm']==a]
        desc[a]=dict(cases=len(rows),mean_event_age_ms=float(np.mean([r['event_to_motor_ms'] for r in rows])),median_event_age_ms=float(np.median([r['event_to_motor_ms'] for r in rows])),
           span_event_age_ms=[min(r['event_to_motor_ms'] for r in rows),max(r['event_to_motor_ms'] for r in rows)],
           first_stop_frame_histogram={i:sum(r['first_stop_frame']==i for r in rows) for i in sorted({r['first_stop_frame'] for r in rows})},
           advance_m=describe([r['max_forward_m'] for r in rows]),advance_at_event_speed=describe([r['event_root_speed_m_s'] for r in rows]),
           stopped_velocity=describe([r['end_root_speed_m_s'] for r in rows]))
    for a,b in [('C','S2'),('C','S8'),('S2','S8')]:
        key=a+'_vs_'+b;contrasts[key]={}
        for m,units in [('event_to_motor_ms','ms'),('max_forward_m','cm')]:
            coef=1. if units=='ms' else 100.
            rr=[[coef*(tr[k][b][m]-tr[k][a][m]) for k in ('positive','negative','hold')] for tr in data.values()]
            vec=np.asarray(rr,dtype=float);seed=vec.mean(axis=1)
            stat=describe(seed);sd=stat['sd'];stat['lower95_one_sided']=float(stat['mean']-student.ppf(.95,len(seed)-1)*sd/np.sqrt(len(seed)))
            stat.update(faster=int(np.sum(vec>1e-7)),equivalent=int(np.sum(np.abs(vec)<=1e-7)),slower=int(np.sum(vec< -1e-7)),
                        turn_positive=describe(vec[:,0]),turn_negative=describe(vec[:,1]),hold=describe(vec[:,2]))
            contrasts[key][units]=stat
    turn=[r for r in all_rows if r['branch']!='hold']
    qa=dict(assigned=len(all_rows),n_seeds=len(data),frames=sum(102 for _ in all_rows),native_actor_vectors=sum(170 for _ in all_rows),
            distinct_motor_preview_packets=len({r['wire_sha'] for r in all_rows}),cases_with_complete_world_qa=sum(all(r['certified_v2_world_snapshots']) for r in all_rows),
            certified_snapshots=sum(sum(r['certified_v2_world_snapshots']) for r in all_rows),turn_command_duration_ms=describe([1000*r['turn_requested_s'] for r in turn]),
            absolute_yaw_until_stop_deg=describe([abs(r['actual_delta_yaw_until_brake_deg']) for r in turn]),
            peak_yaw_within_400ms_after_stop_deg=describe([r['peak_body_yaw_in_first_400ms_after_brake_deg'] for r in turn]))
    (ROOT/'native-results.json').write_text(json.dumps(dict(qa=qa,policies=desc,positive_gain_earlier_or_shorter=contrasts),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
