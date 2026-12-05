"""Summarize complete native physics, camera and actuator clocks with every intended frame."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
LIMIT_MS=1000/30

def read(p):return json.loads(p.read_text())
def q95(a):
    q=float(np.quantile(a,.95,method='inverted_cdf'))
    return q if np.isfinite(q) else None


def review(directory):
    base=directory/'vision';w=read(base/'wall-clock.json');frames=w['frames']
    if not frames:
        return {k:w[k] for k in ('real_time_factor','host_elapsed_s','host_components')}
    ctrl=read(base/'controller.json');n=ctrl['frame_count'];app=ctrl['applied'];deliver=base/'async-delivery.json'
    assert len(frames)==len(ctrl['rows'])==n and len({r['frame_id'] for r in app})==len(app)
    assert [r['frame_id'] for r in frames]==list(range(n))
    with np.load(directory/'physics/trajectory.npz') as raw:
        ticks=raw['joint_target_applied_s'];cmd=raw['body_command_m_s_rad_s'][0];targets=raw['joint_target_issued_rad'][0]
        assert np.all(np.isfinite(targets)) and targets.shape[1]==12
        for row in app:
            ix=int(np.abs(ticks-row['t']).argmin());joint=targets[ix]
            assert abs(ticks[ix]-row['t'])<1e-10 and abs(cmd[ix,2]-row['yaw'])<1e-5
            assert len(row['action_sha256'])==64
    scheduled=[r['scheduled_center_to_use_ms'] if r['host_used_s'] is not None else np.inf for r in frames]
    observed=[r['observed_center_to_use_ms'] if r['host_used_s'] is not None else np.inf for r in frames]
    used=[r['host_used_s'] for r in frames if r['host_used_s'] is not None];centers=[r['observed_center_s'] for r in frames]
    out=dict(intended_frames=n,applied=len(used),within_nominal_budget=int(np.sum(np.array(scheduled)<=LIMIT_MS)),within_observed_budget=int(np.sum(np.array(observed)<=LIMIT_MS)),
             scheduled_center_to_applied_p95_ms=q95(scheduled),observed_center_to_applied_p95_ms=q95(observed),
             active_center_rate_hz=(n-1)/(centers[-1]-centers[0]),active_applied_rate_hz=(len(used)-1)/(used[-1]-used[0]),
             real_time_factor=w['real_time_factor'],sim_elapsed_s=w['sim_elapsed_s'],host_elapsed_s=w['host_elapsed_s'],
             qualified_actuator_deadline=q95(scheduled) is not None and q95(scheduled)<=LIMIT_MS)
    if deliver.is_file():
        events=read(deliver);assert [r['frame_id'] for r in events]==list(range(n));times=np.array([r['wall_completed'] for r in events]);
        out['delivered_frames']=len(times);out['active_delivered_rgb_hz']=(n-1)/(times[-1]-times[0]);out['host_interframe_p95_ms']=q95(np.diff(times)*1000.)
        if 'epoch_monotonic_s' in w:
            delay=1000*(times-w['epoch_monotonic_s']-np.array(centers));out['center_to_delivered_rgb_p95_ms']=q95(delay)
    if (base/'quadrature-audit.json').exists():
        qa=read(base/'quadrature-audit.json');out['every_frame_GS96_qualified']=bool(qa['passed']);out['independent_delivered_RGB_checksums']=qa['delivered_rgb_checksum_reproduced']
    if 'host_components' in w:out['host_components']=w['host_components']
    return out

if __name__=='__main__':
    reports={f.parent.parent.name:review(f.parent.parent) for f in sorted(ROOT.glob('*/vision/wall-clock.json'))};(ROOT/'benchmark-summary.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
    for k,v in reports.items():
        if k.startswith('holdout') or k=='deadline24-g3': print(k,{x:round(v[x],3) if isinstance(v[x],float) else v[x] for x in ('real_time_factor','applied','within_nominal_budget','active_delivered_rgb_hz','scheduled_center_to_applied_p95_ms','observed_center_to_applied_p95_ms','center_to_delivered_rgb_p95_ms')})
