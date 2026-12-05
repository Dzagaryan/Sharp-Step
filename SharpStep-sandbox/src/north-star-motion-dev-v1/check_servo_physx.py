"""Replay native callback order and values against the Isaac recorder in one fresh process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE=Path(__file__).resolve().parent
STAND=HERE.parents[1]
sys.path.insert(0,str(STAND/'control_gs'))


class Probe:
    def __init__(self):
        from servo_motion import ServoMotion
        self.motion=ServoMotion();self.tele=[];self.feet=[];self.poses=[];self.commands=[];self.actions=[];self.forecasts=[]

    def telemetry(self,t,g,a,q,dq,contacts):
        self.motion.telemetry(t,g,a,q,dq,contacts)
        self.tele.append((t,np.r_[g,a],np.r_[q,dq],contacts))

    def stance(self,t,local,contacts):
        assert t==self.tele[-1][0]
        np.testing.assert_array_equal(contacts,self.tele[-1][-1]);self.feet.append(local)

    def sample(self,t,pos,quat,gyro):
        assert len(self.feet)==len(self.tele)==len(self.poses)+1
        np.testing.assert_array_equal(gyro,self.tele[-1][1][:3]);self.poses.append((pos,quat))
        if t>=.25 and round(t*200)%10==0:
            self.forecasts.append(self.motion.predict(t-.01,t))

    def steer(self,t,yaw):return yaw

    def issued(self,t,body,targets):
        self.motion.issued(t,body,targets);self.commands.append((t,body,targets))

    def applied(self,t,yaw,action):
        assert t==self.commands[-1][0] and self.commands[-1][1][2]==yaw
        self.actions.append(action)


def run():
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device='cpu')
    from motions_isaac import collect
    args=argparse.Namespace(clip='01',assets=STAND/'assets/go2-rough',design=STAND/'runs/go2-gs-corpus-v1/design.json',output=Path(sys.argv[1]))
    probe=Probe();collect(args,probe)
    with np.load(args.output/'trajectory.npz') as z:
        for key,index in [('imu',1),('joints',2),('contacts_n',3)]: np.testing.assert_array_equal(z[key][0],np.stack([row[index] for row in probe.tele]))
        np.testing.assert_array_equal(z['foot_position_b_m'][0],np.stack(probe.feet))
        for key,index in [('camera_position_m',0),('camera_orientation_wxyz',1)]:np.testing.assert_array_equal(z[key][0],np.stack([p[index] for p in probe.poses]))
        idx=z['joint_target_issued_s']>=0
        np.testing.assert_array_equal(z['joint_target_issued_rad'][0,idx],np.stack([e[2] for e in probe.commands]))
        np.testing.assert_array_equal(z['body_command_m_s_rad_s'][0,idx],np.stack([e[1] for e in probe.commands]))
        with np.load(STAND/'runs/go2-gs-corpus-v1/motion/01.npz') as old:
            for key in ('imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz','body_command_m_s_rad_s','joint_target_issued_rad'):
                np.testing.assert_array_equal(z[key][0],old[key])
    assert np.isfinite(probe.forecasts).all() and np.max(np.abs(probe.forecasts))>0
    summary=dict(clip='01',seed=263026,native_telemetry=len(probe.tele),stance_records=len(probe.feet),native_pose=len(probe.poses),
                 issued_commands=len(probe.commands),applied_commands=len(probe.actions),actual_online_forecasts=len(probe.forecasts),
                 parity_to_unmodified_preregistered_physics='bit-equal trajectory and commands',
                 recorder_sha256=hashlib.sha256((STAND/'control_gs/motions_isaac.py').read_bytes()).hexdigest())
    (HERE/'servo-physx-check.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__':
    try:run()
    except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
