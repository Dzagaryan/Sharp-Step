"""Verify issued motor packet against recorded next 200-Hz target, and the active body yaw against frame IDs."""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'pointing-model'
def run(root):
    design=json.loads((root/'design.json').read_text());n=nf=nt=0;maxt=maxq=0.;total=0
    for case in design['clips']:
        for arm in ('learn_visual','learn_gyro','gyro_visual'):
            f=root/'runs'/case['clip_id']/arm
            assert (f/'metrics.json').is_file()
            r=json.loads((f/'vision/pointing.json').read_text())['writes'];ctrl=json.loads((f/'vision/controller.json').read_text())
            used={round(j['t']*50):j['frame_id'] for j in ctrl['applied']}
            with np.load(f/'physics/trajectory.npz') as z:
                t=z['time_s'];at=z['joint_target_applied_s'];iss=z['joint_target_issued_rad'][0];jt=z['joint_target_rad'][0]
                bissue=z['body_command_policy_use_s'];b=z['body_command_m_s_rad_s'][0,:,2]
                for row in r:
                    a=row['apply_s'];idx=np.argmin(np.abs(at-a));q=np.searchsorted(t,a+1e-7)
                    assert q<len(t);dt=t[q]-a
                    np.testing.assert_allclose(dt,.005,atol=1e-8,rtol=0)
                    diff=float(np.max(abs(iss[idx]-jt[q])));maxq=max(maxq,diff);assert diff<=2e-6
                    bc=np.argmin(np.abs(bissue-a));np.testing.assert_allclose(b[bc],row['yaw_applied'],atol=1e-6,rtol=0)
                    k=round(a*50)
                    if k in used:
                        # Frame may lack a detectable target; its existing prior source is then retained.
                        nf+=1;n+=int(row['frame']==used[k]);nt+=int(2<=k<=60)
                    total+=1;maxt=max(maxt,float(dt))
    out=dict(routes=len(design['clips'])*3,total_recorded_joint_writes=total,all_12_next_physics_max_abs_rad=maxq,next_physics_delay_s=maxt,
      newly_accepted_frames=nf,accepted_equal_source=n,accepted_in_scoring_ticks=nt)
    (HERE/('motors-old.json' if root==P else 'motors-optimized.json')).write_text(json.dumps(out,indent=1)+'\n');print(out)
if __name__=='__main__':run(P if sys.argv[1]=='old' else P/'optimized')
