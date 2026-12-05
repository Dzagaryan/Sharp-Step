"""Recompute expected and observed host ages, throughput, eligibility and all denominators."""
from pathlib import Path
import json
import numpy as np
from summarize import ROOT, LIMIT_MS, review, q95

GROUPS={'fixed_phase_zero':[f'holdout-{i:02d}' for i in range(1,4)],'phase_minus2':[f'phasehold-{i:02d}' for i in range(1,4)],
        'gather_phase_minus2':[f'gatherhold-{i:02d}' for i in range(1,6)]}

def group(keys):
    data={};scheduled=[];observed=[];render_lag=[];gap=[]
    for key in keys:
        d=ROOT/key;row=review(d);data[key]=row
        w=json.loads((d/'vision/wall-clock.json').read_text());timeline=w['frames'];asyncs=json.loads((d/'vision/async-delivery.json').read_text())
        for f,a in zip(timeline,asyncs):
            scheduled.append(f['scheduled_center_to_use_ms'] if f['host_used_s'] is not None else np.inf)
            observed.append(f['observed_center_to_use_ms'] if f['host_used_s'] is not None else np.inf)
            delivered=a['wall_completed']-w['epoch_monotonic_s'];render_lag.append((delivered-f['observed_center_s'])*1000.)
            gap.append((f['host_used_s']-delivered)*1000. if f['host_used_s'] is not None else np.inf)
    def extent(name):return [float(min(v[name] for v in data.values())),float(max(v[name] for v in data.values()))]
    return dict(by_episode=data,runs=len(keys),frames=len(scheduled),applied=sum(v['applied'] for v in data.values()),within_one_period=sum(v['within_nominal_budget'] for v in data.values()),
                episodes_passing_deadline=sum(v['qualified_actuator_deadline'] for v in data.values()),pooled_scheduled_center_to_apply_p95_ms=q95(scheduled),
                pooled_observed_center_to_apply_p95_ms=q95(observed),diagnostic_center_to_rgb_p95_ms=q95(render_lag),diagnostic_rgb_to_apply_p95_ms=q95(gap),
                actual_camera_rate_hz_range=extent('active_delivered_rgb_hz'),scheduled_p95_range_ms=extent('scheduled_center_to_applied_p95_ms'),
                checksums_verified=sum(v.get('independent_delivered_RGB_checksums',0) for v in data.values()),episodes_passing_all_GS96=sum(v.get('every_frame_GS96_qualified',False) for v in data.values()))

if __name__=='__main__':
    groups={k:group(v) for k,v in GROUPS.items()};(ROOT/'qualification.json').write_text(json.dumps(groups,indent=2,allow_nan=False)+'\n')
    for k,v in groups.items():print(k,{x:y for x,y in v.items() if x not in ('by_episode','actual_camera_rate_hz_range','scheduled_p95_range_ms')},v['actual_camera_rate_hz_range'],v['scheduled_p95_range_ms'])
