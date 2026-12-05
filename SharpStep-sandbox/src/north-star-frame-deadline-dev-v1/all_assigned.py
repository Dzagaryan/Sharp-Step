"""A necessary motor-control condition for all assigned RGB at fixed native ingress times."""
import collections
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
D=read(ROOT/'design.json')
O=ROOT.parent/D['source']/'cases'/('collider-02-'+D['arm'])
ctrl=read(O/'vision/controller.json');frames=ctrl['rows']
ticks=read(O/'vision/task-yaw.json')['rows']
assert len(frames)==900 and all(v[-1]==0 for v in D['route']['command_waypoints']) and D['route'].get('heading_target') is None
rule=read(ROOT.parent/D['source']/'design.json')['challenge']
slots=collections.defaultdict(list)
for r in frames:
    slots[math.ceil(r['output_s']*50-1e-8)].append(r['frame_id'])
with np.load(O/'physics/trajectory.npz') as z,np.load(O/'vision/all-actor-applications.npz') as a:
    actor=a['raw_actor_12'];at=a['applied_sim_s'];body=z['body_command_m_s_rad_s'][0]
    applied=body[np.searchsorted(z['body_command_policy_use_s'],at-1e-9)]
assert len(at)==len(actor)==len(ticks)-1 or len(at)==len(actor)==len(ticks)
def request(f):
    u=frames[f]['target_u_px']
    return 0. if u is None else float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
def final(v,off):
    return float(np.float32(np.clip(v+off,-rule['max_abs_command_rad_s'],rule['max_abs_command_rad_s'])))
last=0.;records=[]
for k,row in enumerate(ticks):
    t=k/50
    assert abs(row[0]-t)<1e-8
    f=max(slots[k],default=None)
    previous=last
    if f is not None:last=request(f)
    off=rule['yaw_offset_rad_s'] if rule['turn_start_s']<=t<rule['turn_return_s'] else -rule['yaw_offset_rad_s'] if rule['turn_return_s']<=t<rule['end_s'] else 0.
    assert abs(last-row[1])<1e-9 and abs(row[2]-off)<1e-9 and abs(final(last,off)-row[3])<1e-7,(k,row,last)
    if k<len(at):
        assert abs(t-at[k])<1e-8 and np.float32(final(last,off)).tobytes()==applied[k,2].tobytes()
    records.append(dict(k=k,selected=f,prior=previous,off=off,yaw=final(last,off)))
by_id={}
for i in range(900):
    tick=int(math.ceil(frames[i]['output_s']*50-1e-8))
    pending=[j for j in slots[tick] if j!=i]
    v=request(max(pending)) if pending else records[tick]['prior']
    different=None
    for u in range(tick,len(at)):
        r=records[u]
        if u>tick and r['selected'] is not None:break
        if final(v,r['off'])!=r['yaw']:
            different=u
            break
    by_id[i]=dict(first_changed_tick=different,original=frames[i]['status'],source_tick=tick)
probes=set(D['probes'])
for n in probes:
    a=read(ROOT/'cases'/f'{n}-base'/'branch.json')['applied']
    b=read(ROOT/'cases'/f'{n}-omit'/'branch.json')['applied']
    actual=next((x['tick'] for x,y in zip(a,b) if np.float32(x['actual_yaw']).tobytes()!=np.float32(y['actual_yaw']).tobytes()),None)
    assert actual==by_id[n]['first_changed_tick']
n=sum(x['first_changed_tick'] is not None for x in by_id.values())
out=dict(assigned=900,motor_writes=len(actor),reconstructed_yaws=len(ticks),necessary_condition=n,provably_identical=900-n,
    fraction_upper_bound=n/900,original_used=sum(x['status']=='used' for x in frames),
    breakdown={k:dict(identical=sum(q['first_changed_tick'] is None and q['original']==k for q in by_id.values()),
                     different_input=sum(q['first_changed_tick'] is not None and q['original']==k for q in by_id.values())) for k in ('used','target_lost')},
    validated_probes=sorted(probes),frame=by_id)
(ROOT/'all-assigned.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items() if k!='frame'})
