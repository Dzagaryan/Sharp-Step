"""Shared causal shutter selection for replay and the paced simulated camera."""
from pathlib import Path
import importlib.util

ABS=Path(__file__).resolve().parent.parent/'north-star-absolute-shutter-dev-v1'
spec=importlib.util.spec_from_file_location('sharpstep_absolute_shutter_policy', ABS/'policy.py')
absolute=importlib.util.module_from_spec(spec)
spec.loader.exec_module(absolute)
THRESHOLD=absolute.read(ABS/'threshold.json')['threshold_px']
assert THRESHOLD==1.913800640424501
POLICIES=('S','C_active','C_onset','F2','F8')


def decide(head, center_s, kind, receipt=None):
    """Head receives chronological telemetry. C receipt = {'sim_s':arrival, 'packet':...}."""
    if kind not in POLICIES:
        raise ValueError(kind)
    if receipt is not None and kind not in ('C_active','C_onset'):
        raise ValueError('This shutter observer has no command channel')
    lock_s=absolute.lock_time(center_s)
    if kind in ('F2','F8'):
        return dict(ms=int(kind[1:]),cutoff_s=lock_s,score_px=None,sensor_ready=None,
                    sensor_short=False,plan_active=False,plan_override=False,receipt_seen=False)
    score=absolute.proxy(head.predict(center_s,lock_s,'S_joint'))
    sensor_ready=bool(head.last_valid)
    sensor_short=sensor_ready and absolute.use_short(score,THRESHOLD)
    seen=receipt is not None and receipt['sim_s']<=lock_s+1e-10
    active=False
    if seen:
        packet=receipt['packet']
        end=packet['end_sim_s']
        if kind=='C_onset':
            end=min(end,packet['apply_sim_s']+2/30)
        active=(packet['yaw_rad_s']!=0 and packet['apply_sim_s']<=center_s<end)
    return dict(ms=2 if sensor_short or active else 8,cutoff_s=lock_s,score_px=score,sensor_ready=sensor_ready,
                sensor_short=sensor_short,plan_active=active,plan_override=active and not sensor_short,receipt_seen=seen)
