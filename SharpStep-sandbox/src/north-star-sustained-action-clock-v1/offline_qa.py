"""Exercise all frozen camera and controller cuts on historical data only (no physics inference)."""
import json
import numpy as np
from pilot import ROOT,Pilot
d=json.loads((ROOT/"design.json").read_text())
qa={}
for spec in d["clips"]:
    clip=spec['clip_id'];src=ROOT.parent/d['source']/'cases'/(clip+'-'+d['reference_arm'])
    stages=json.loads((src/'vision/photon-stages.json').read_text())['frames']
    with np.load(src/'physics/trajectory.npz') as f:
        t=f['time_s'];xyz=f['camera_position_m'][0];quat=f['camera_orientation_wxyz'][0];yaw=f['body_command_m_s_rad_s'][0,:,2];tick=f['body_command_policy_use_s']
    for label in d['probe_frames']:
        i=int(label);c=(i+.5)/30;model=Pilot(spec,src,i,0,ROOT)
        selected=np.flatnonzero((t<=.025)|((t>=c-.05)&(t<=c+.34)))
        for k in selected:
            model.sample(t[k],xyz[k],quat[k],None)
            if k%4==0:
                actual=model.steer(t[k],0.)
                old=float(yaw[np.flatnonzero(np.isclose(tick,t[k],atol=1e-9,rtol=0))[0]])
                if abs(old-actual)>1e-6:raise ValueError(f'{clip}/{i} control mismatch at {t[k]}: {old}, {actual}')
        model.noise.close()
        ids=list(range(i,i+10))
        eq=[model.rgb[j]['enhanced_sha']==stages[j]['enhanced_rgb_sha256'] and model.rgb[j]['noisy_sha']==stages[j]['noisy_rgb_sha256']
               and model.rgb[j]['integral_sha']==stages[j]['integrated_rgb_sha256'] for j in ids]
        if not all(eq):raise ValueError(f'{clip}/{i} pixel mismatch {eq}')
        qa[clip+'-'+label]=dict(verified_live_photon_frames=len(eq),verified_archive_camera_nominal_actions=True,fork_s=model.fork/50,last_pre_fork_yaw=model.prior[model.fork-1],new_yaw=model.calls[model.fork]['yaw'])
(ROOT/'offline-qa.json').write_text(json.dumps(qa,indent=2)+'\n')
