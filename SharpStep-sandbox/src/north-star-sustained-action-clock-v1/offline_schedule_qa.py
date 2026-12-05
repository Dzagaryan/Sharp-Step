"""Preflight the FIFO probe hold, 20ms rounding and live feedback resumption for every trial."""
import json
from pilot import Pilot, ROOT
d=json.loads((ROOT/'design.json').read_text())
output={}
for clip,probe,dose in d['order']:
    spec=next(r for r in d['clips'] if r['clip_id']==clip)
    src=ROOT.parent/d['source']/'cases'/(clip+'-'+d['reference_arm'])
    old=json.loads((src/'vision/controller.json').read_text())['rows']
    m=Pilot(spec,src,probe,dose,ROOT)
    m.steer((m.fork-1)/50.,0.)
    old_yaw=m.last_yaw;branch=[]
    for tick in range(m.fork,m.release+4):
        i=m.slots.get(tick)
        if i is not None:
            # Stand-in pixels from old route for scheduling preflight only, never a trajectory outcome.
            m.rgb[i]={'target_u':old[i]['target_u_px']}
        yaw=m.steer(tick/50.,0.);r=m.calls[tick]
        if tick<m.release:
            assert r['kind']==('positive_step' if dose<0 else 'perturbation_hold')
            assert yaw==(.5 if dose<0 else old_yaw)
        if tick==m.release and dose>=0:
            assert r['kind']=='live_rgb' and r['frame']==probe
        if tick>m.release and r['frame'] is not None:
            assert r['frame']>probe
        branch.append(r)
    m.noise.close();output[f"{clip}-{probe}-{dose}"]=dict(fork_tick=m.fork,release_tick=m.release,expected_age_ms=(m.release/50-(probe+.5)/30)*1000,
            held_policy_ticks=m.release-m.fork,control_schedule_ok=True)
(ROOT/'offline-schedule-qa.json').write_text(json.dumps(output,indent=2)+'\n')
