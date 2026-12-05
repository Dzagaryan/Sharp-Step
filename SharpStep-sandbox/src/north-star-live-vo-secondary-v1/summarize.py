"""Route-level paired results and independent native-pose audit for the VO transfer check."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from run import HERE,LIVE,DESIGN,KEYS

METRICS={'error_deg':'mean_rotation_error_deg_with_fallback','lost_fraction':'lost_fraction','drift_deg':'final_integrated_error_deg'}
routes=[json.loads((HERE/'routes'/f"{r['clip_id']}.json").read_text()) for r in DESIGN['clips']]
assert len(routes)==12 and len({r['seed'] for r in routes})==12
rng=np.random.default_rng(266771)
strata=sorted({r['surface'] for r in routes})
draw=np.column_stack([rng.choice(ix,(20000,len(ix)),replace=True) for terrain in strata if (ix:=[i for i,r in enumerate(routes) if r['surface']==terrain])])


def stats(delta):
    x=np.asarray(delta)
    return dict(mean=float(x.mean()),paired_95=np.quantile(x[draw].mean(1),[.025,.975]).tolist())


def moments(rows):
    n=sum(a['n_success'] for a in rows);lost=sum(a['lost'] for a in rows)
    reasons=Counter(z['status'] for r in rows for z in r['intervals'])
    return {'scheduled':sum(a['scheduled'] for a in rows),'successes':n,'lost':lost,'lost_percent':100*lost/84,
            'relative_rotation_error_deg':float(np.mean([a['mean_rotation_error_deg_with_fallback'] for a in rows])),
            'mean_relative_rotation_successful_intervals_only_deg':sum(r['sum_error_success_only'] for r in rows)/n if n else None,
            'identity_baseline_error_deg':float(np.mean([a['identity_only_mean_error_deg'] for a in rows])),
            'mean_final_integrated_drift_deg':float(np.mean([a['final_integrated_error_deg'] for a in rows])),
            'failure_counts':dict(reasons)}


def contrast(a,b):
    # Positive = improvement in the second collection, in degrees or absolute lost fraction.
    return {k:stats([r[v]-s[v] for r,s in zip(a,b)]) for k,v in METRICS.items()}


def native_audit():
    maximum=0.
    for group in routes:
        for name in KEYS:
            path=LIVE/group['clip_id']/'1000'/name
            times=np.array([r['center_s'] for r in json.loads((path/'vision/controller.json').read_text())['rows']])
            with np.load(path/'physics/trajectory.npz') as motion:
                t=motion['time_s'];q=motion['camera_orientation_wxyz'][0][:,[1,2,3,0]]
                native=Slerp(t,Rotation.from_quat(q))(times)
            with np.load(path/'vision/frames.npz') as z:
                saved=Rotation.from_matrix(z['rotation'])
            maximum=max(maximum,float(np.rad2deg((saved.inv()*native).magnitude()).max()))
    if maximum>.001:raise AssertionError(f'Saved reference orientations differ from native physics by {maximum} degrees')
    return maximum


def main():
    primary='-'.join(DESIGN['primary'])
    arms={}
    for name in KEYS:
        raw=[r['arms'][name]['raw'] for r in routes];out=[r['arms'][name]['output'] for r in routes]
        arms[name]={'raw':moments(raw),'output':moments(out),'paired_gain_within_identical_trajectory':contrast(raw,out)}
    baselines={}
    cand=[r['arms'][primary]['output'] for r in routes]
    for c in KEYS:
        if c!=primary:
            baselines[c]=contrast([r['arms'][c]['output'] for r in routes],cand)
    ref=arms['fixed8-photon_raw'];assert ref['raw']==ref['output']
    assert all(v[b]['scheduled']==84 for v in arms.values() for b in ('raw','output'))
    maximum=native_audit()
    out={'scope':'Secondary descriptive monocular angular VO on completed Isaac PhysX camera streams. Pair inputs within rollouts; cross-policy output comparisons pair scenario seeds and may have different actual motion. All failures in scored error use zero-rotation hold. No linear speed, metric translation, or additional online activity.',
         'physical_scenarios':12,'simulated_physical_rollouts':84,'intervals_per_input':588,'stream_interval_estimations':1176,
         'primary_from_live_design':primary,'mean_angular_gain_and_less_loss_positive':True,'route_bootstrap_replicates':20000,
         'opencv':cv2.__version__,'max_saved_vs_native_SLERP_rotation_deg':maximum,'by_arm':arms,
         'primary_output_gain_vs_other_arm_outputs_paired_by_scenario':baselines}
    (HERE/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('PASS: 84 native pose streams; maximum angular discrepancy deg',maximum)
    for name,v in arms.items():print(name,[(k,round(v[k]['relative_rotation_error_deg'],3),v[k]['lost']) for k in ('raw','output')])


if __name__=='__main__':main()
